from __future__ import annotations

import asyncio
import unittest

import httpx

from core.context_manager import ContextManager
from core.judge import LocalJudge
from core.router import (
    RouterOutput, RoutingStrategy, TextComplexity, TranslationRouter, classify_text,
)
from providers.base import BaseProvider, ProviderError, ProviderTier, TranslationCandidate
from providers.openai_provider import NVIDIA_NIM_BASE_URL, OpenAICompatibleProvider


class MockProvider(BaseProvider):
    """Deterministic async mock provider with configurable delay, output, and failure mode."""

    def __init__(
        self,
        name: str,
        tier: ProviderTier,
        response_text: str = "Çeviri",
        delay_s: float = 0.01,
        should_fail: bool = False,
    ) -> None:
        super().__init__(name=name, tier=tier)
        self.response_text = response_text
        self.delay_s = delay_s
        self.should_fail = should_fail
        self.calls = 0

    async def _do_translate(
        self,
        text: str,
        system_prompt: str = "",
        glossary: dict[str, str] | None = None,
    ) -> str:
        self.calls += 1
        await asyncio.sleep(self.delay_s)
        if self.should_fail:
            raise ProviderError(f"{self.name} HTTP 429", status_code=429)
        return self.response_text


class LocalJudgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.judge = LocalJudge()

    def test_judge_scoring_rules_and_sub_2ms_speed(self) -> None:
        source = "The Tarnished must travel to Leyndell before the storm arrives."
        glossary = {"Tarnished": "Lekeli", "Leyndell": "Leyndell"}

        # Good contextual candidate respecting glossary (+30 -> 130)
        c_good = TranslationCandidate(
            provider_name="nvidia-nim",
            tier=ProviderTier.CONTEXT,
            text="Lekeli, fırtına gelmeden önce Leyndell'e seyahat etmelidir.",
            latency_ms=320.0,
        )
        # Candidate leaking English words (-40) and missing glossary
        c_leak = TranslationCandidate(
            provider_name="fast-mt",
            tier=ProviderTier.FAST,
            text="The Tarnished must travel to Leyndell before fırtına.",
            latency_ms=120.0,
        )
        # Candidate with LLM chatter (-20) and abnormal length (>135%, -30)
        c_chatter = TranslationCandidate(
            provider_name="chatty-llm",
            tier=ProviderTier.CONTEXT,
            text=(
                "İşte çeviriniz: Lekeli karakteri fırtına kopmadan hemen önce "
                "Leyndell şehrine doğru mutlaka yolculuk yapmalıdır. Not: Özel isim korundu."
            ),
            latency_ms=400.0,
        )

        j_good = self.judge.score_candidate(source, c_good, glossary=glossary)
        j_leak = self.judge.score_candidate(source, c_leak, glossary=glossary)
        j_chatter = self.judge.score_candidate(source, c_chatter, glossary=glossary)

        self.assertEqual(j_good.score, 130)
        self.assertLessEqual(j_leak.score, 60)
        self.assertLessEqual(j_chatter.score, 80)

        winner, elapsed_ms = self.judge.select_best(
            source, [c_leak, c_chatter, c_good], glossary=glossary
        )
        self.assertEqual(winner.candidate.provider_name, "nvidia-nim")
        self.assertLess(elapsed_ms, 2.0)

    def test_judge_tie_breaker_prefers_fast_for_short_and_context_for_dialogue(self) -> None:
        c_fast = TranslationCandidate("deepl", ProviderTier.FAST, "Kapıyı hemen aç.", 100.0)
        c_ctx = TranslationCandidate("gemini", ProviderTier.CONTEXT, "Kapıyı hemen aç.", 150.0)

        short_winner, _ = self.judge.select_best(
            "Open the door now.", [c_ctx, c_fast], is_short_text=True
        )
        self.assertEqual(short_winner.candidate.provider_name, "deepl")

        dialogue_winner, _ = self.judge.select_best(
            "Open the door now.", [c_fast, c_ctx], is_short_text=False
        )
        self.assertEqual(dialogue_winner.candidate.provider_name, "gemini")


class RouterAndProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_pre_router_classification(self) -> None:
        ctx = ContextManager(initial_glossary={"Stormveil": "Fırtınapeçe"})
        self.assertEqual(classify_text("Where did he go?", ctx), TextComplexity.SHORT)
        self.assertEqual(
            classify_text("Now we can finally rest before the long road ahead.", ctx),
            TextComplexity.STANDARD,
        )
        # Short text but contains glossary term -> COMPLEX
        self.assertEqual(classify_text("Welcome to Stormveil!", ctx), TextComplexity.COMPLEX)

    async def test_progressive_refinement_emits_fast_then_updates_when_dissimilar(self) -> None:
        fast = MockProvider(
            "fast-api",
            ProviderTier.FAST,
            response_text="Şimdi uzun yoldan önce dinlenebiliriz.",
            delay_s=0.01,
        )
        strong = MockProvider(
            "strong-llm",
            ProviderTier.CONTEXT,
            response_text="Önümüzdeki meşakkatli yolculuktan evvel nihayet soluklanabiliriz.",
            delay_s=0.05,
        )
        router = TranslationRouter([fast, strong], strategy=RoutingStrategy.PROGRESSIVE)
        updates: list[RouterOutput] = []

        source = "Now we can finally rest before the long road ahead."
        final = await router.translate_subtitle(source, on_update=updates.append)

        self.assertEqual(len(updates), 2)
        self.assertEqual(updates[0].provider_name, "fast-api")
        self.assertFalse(updates[0].is_refinement)
        self.assertEqual(updates[1].provider_name, "strong-llm")
        self.assertTrue(updates[1].is_refinement)
        self.assertEqual(final, updates[1])
        await router.aclose()

    async def test_progressive_refinement_skips_second_update_when_similar(self) -> None:
        fast = MockProvider(
            "fast-api",
            ProviderTier.FAST,
            response_text="Önümüzdeki uzun yoldan önce nihayet dinlenebiliriz.",
            delay_s=0.01,
        )
        strong = MockProvider(
            "strong-llm",
            ProviderTier.CONTEXT,
            response_text="Önümüzdeki uzun yoldan önce nihayet dinlenebiliriz!",
            delay_s=0.04,
        )
        router = TranslationRouter([fast, strong], strategy=RoutingStrategy.PROGRESSIVE)
        updates: list[RouterOutput] = []

        await router.translate_subtitle(
            "Now we can finally rest before the long road ahead.",
            on_update=updates.append,
        )
        self.assertEqual(len(updates), 1)
        self.assertEqual(updates[0].provider_name, "fast-api")
        await router.aclose()

    async def test_bounded_window_waits_for_patience_window_and_drops_late_provider(self) -> None:
        p_fast_bad = MockProvider(
            "fast-leaking",
            ProviderTier.FAST,
            response_text="The merchant went to the castle before the storm.",
            delay_s=0.01,
        )
        p_good_in_window = MockProvider(
            "nim-good",
            ProviderTier.CONTEXT,
            response_text="Tüccar fırtınadan önce kaleye gitti.",
            delay_s=0.06,
        )
        p_too_slow = MockProvider(
            "slow-llm",
            ProviderTier.CONTEXT,
            response_text="Tüccar fırtına çıkmadan evvel kaleye doğru gitti.",
            delay_s=0.45,
        )
        router = TranslationRouter(
            [p_fast_bad, p_good_in_window, p_too_slow],
            strategy=RoutingStrategy.BOUNDED_WINDOW,
            bounded_window_ms=160,
        )
        updates: list[RouterOutput] = []

        out = await router.translate_subtitle(
            "The merchant went to the castle before the storm.",
            on_update=updates.append,
        )
        self.assertIsNotNone(out)
        assert out is not None
        self.assertEqual(len(updates), 1)
        self.assertEqual(out.provider_name, "nim-good")
        await router.aclose()

    async def test_stale_guard_discards_outdated_generation(self) -> None:
        slow = MockProvider(
            "slow-api",
            ProviderTier.CONTEXT,
            response_text="Eski replik çevirisi.",
            delay_s=0.15,
        )
        router = TranslationRouter([slow], strategy=RoutingStrategy.SMART_SINGLE)
        updates: list[RouterOutput] = []

        task1 = asyncio.create_task(
            router.translate_subtitle(
                "First long dialogue line that takes a while to translate.",
                on_update=updates.append,
            )
        )
        await asyncio.sleep(0.03)
        # New dialogue line arrives and bumps generation_id before task1 finishes
        router.next_generation()
        res1 = await task1
        self.assertIsNone(res1)
        self.assertEqual(updates, [])
        await router.aclose()

    async def test_circuit_breaker_trips_on_errors_and_high_latency(self) -> None:
        failing = MockProvider(
            "flaky-api",
            ProviderTier.FAST,
            should_fail=True,
            delay_s=0.005,
        )
        backup = MockProvider(
            "backup-api",
            ProviderTier.CONTEXT,
            response_text="Yedek sağlayıcı çevirisi.",
            delay_s=0.005,
        )
        router = TranslationRouter([failing, backup], strategy=RoutingStrategy.SMART_SINGLE)
        updates: list[RouterOutput] = []

        # 2 consecutive errors trip the circuit breaker on 'failing'
        await router.translate_subtitle("Where did the merchant go?", on_update=updates.append)
        await router.translate_subtitle("Where did the merchant go?", on_update=updates.append)
        self.assertFalse(failing.is_healthy())
        self.assertGreater(failing.circuit_remaining_s(), 30.0)

        # Latency-based circuit breaker: 5 requests averaging >1500 ms
        slow_prov = MockProvider("laggy", ProviderTier.FAST)
        for _ in range(5):
            slow_prov.record_success(1700.0)
        self.assertFalse(slow_prov.is_healthy())
        await router.aclose()

    async def test_openai_compatible_provider_works_with_nvidia_nim_endpoint(self) -> None:
        captured_requests: list[httpx.Request] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            captured_requests.append(request)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"role": "assistant", "content": "Kapıyı açmak için kolu çek."}}
                    ]
                },
            )

        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            nim = OpenAICompatibleProvider(
                api_key="nvapi-test-key",
                model="meta/llama-3.1-70b-instruct",
                base_url=NVIDIA_NIM_BASE_URL,
                name="nvidia-nim",
                client=client,
            )
            cand = await nim.translate("Pull the lever to open the gate.")
            self.assertEqual(cand.provider_name, "nvidia-nim")
            self.assertEqual(cand.text, "Kapıyı açmak için kolu çek.")
            self.assertEqual(
                str(captured_requests[0].url),
                "https://integrate.api.nvidia.com/v1/chat/completions",
            )


if __name__ == "__main__":
    unittest.main()
