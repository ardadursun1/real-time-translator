"""Multi-API Orchestration: Pre-Router, Progressive Refinement, Bounded Window, Stale Guard & env setup."""
from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import httpx
from rapidfuzz import fuzz

from core.context_manager import ContextManager
from core.judge import LocalJudge
from providers.base import (
    BaseProvider,
    ProviderError,
    ProviderTier,
    StreamPartialCallback,
    TranslationCandidate,
)
from providers.claude_provider import ClaudeProvider
from providers.deepl_provider import DeepLProvider
from providers.gemini_provider import GeminiProvider
from providers.ollama_provider import DEFAULT_OLLAMA_KEEP_ALIVE, OllamaProvider
from providers.openai_provider import (
    GROQ_BASE_URL, NVIDIA_NIM_BASE_URL, OPENAI_DEFAULT_BASE_URL, OPENROUTER_BASE_URL,
    OpenAICompatibleProvider,
)

logger = logging.getLogger(__name__)

REFINEMENT_SIMILARITY_THRESHOLD = 85.0
DEFAULT_BOUNDED_WINDOW_MS = 175
SHORT_MAX_WORDS = 6
STANDARD_MAX_WORDS = 15

_WHITESPACE_RE = re.compile(r"\s+")


class RoutingStrategy(str, Enum):
    PROGRESSIVE = "progressive"        # Default: Fast immediate + Strong LLM refinement if <85% similar
    BOUNDED_WINDOW = "bounded_window"  # First reply starts 150-200ms patience window, then Local Judge
    SMART_SINGLE = "smart_single"      # Cost-focused: single optimal provider based on Pre-Router


class TextComplexity(str, Enum):
    SHORT = "short"        # 1-6 words without glossary terms
    STANDARD = "standard"  # 7-15 words without glossary terms
    COMPLEX = "complex"    # >15 words or contains glossary term


@dataclass(frozen=True)
class RouterOutput:
    source_text: str
    translated_text: str
    provider_name: str
    strategy: RoutingStrategy
    complexity: TextComplexity
    generation_id: int
    latency_ms: float
    judge_score: int
    is_refinement: bool = False
    is_partial: bool = False


OnTranslationUpdate = Callable[[RouterOutput], None]


def classify_text(text: str, context: ContextManager | None = None) -> TextComplexity:
    """Pre-Router: classify subtitle complexity by word count and glossary term presence."""
    words = [w for w in _WHITESPACE_RE.split(text.strip()) if w]
    if context is not None and context.has_glossary_term(text):
        return TextComplexity.COMPLEX
    if len(words) <= SHORT_MAX_WORDS:
        return TextComplexity.SHORT
    if len(words) <= STANDARD_MAX_WORDS:
        return TextComplexity.STANDARD
    return TextComplexity.COMPLEX


class TranslationRouter:
    """Multi-API Orchestrator with Stale Guard (generation_id), Pre-Router, and Local Judge."""

    def __init__(
        self,
        providers: list[BaseProvider],
        strategy: RoutingStrategy = RoutingStrategy.PROGRESSIVE,
        context_manager: ContextManager | None = None,
        judge: LocalJudge | None = None,
        bounded_window_ms: int = DEFAULT_BOUNDED_WINDOW_MS,
        refinement_threshold: float = REFINEMENT_SIMILARITY_THRESHOLD,
    ) -> None:
        self._providers = list(providers)
        self.strategy = strategy
        self.context = context_manager or ContextManager()
        self.judge = judge or LocalJudge()
        self._bounded_window_s = bounded_window_ms / 1000.0
        self._refinement_threshold = refinement_threshold
        self._generation_id = 0
        self._active_tasks: set[asyncio.Task] = set()

    @property
    def generation_id(self) -> int:
        return self._generation_id

    @property
    def providers(self) -> list[BaseProvider]:
        return list(self._providers)

    def next_generation(self) -> int:
        """Increment generation_id and cancel any in-flight tasks from older subtitle lines."""
        self._generation_id += 1
        for task in list(self._active_tasks):
            if not task.done():
                task.cancel()
        self._active_tasks.clear()
        return self._generation_id

    def _healthy_providers(self) -> list[BaseProvider]:
        return [p for p in self._providers if p.is_healthy()]

    def _select_fast_and_strong(
        self, healthy: list[BaseProvider]
    ) -> tuple[BaseProvider | None, BaseProvider | None]:
        fast_list = [p for p in healthy if p.tier is ProviderTier.FAST]
        ctx_list = [p for p in healthy if p.tier is ProviderTier.CONTEXT]
        if fast_list and ctx_list:
            return fast_list[0], ctx_list[0]
        if len(healthy) >= 2:
            return healthy[0], healthy[1]
        if len(healthy) == 1:
            return healthy[0], None
        return None, None

    async def translate_subtitle(
        self,
        text: str,
        on_update: OnTranslationUpdate,
        *,
        generation_id: int | None = None,
    ) -> RouterOutput | None:
        """Route a subtitle through the configured strategy, emitting updates via on_update."""
        cleaned = text.strip()
        if not cleaned:
            return None

        gen_id = self.next_generation() if generation_id is None else generation_id
        healthy = self._healthy_providers()
        if not healthy:
            logger.warning("No healthy translation providers available.")
            return None

        complexity = classify_text(cleaned, self.context)
        sys_prompt = self.context.format_system_prompt(cleaned)
        matched_glossary = self.context.matching_glossary_terms(cleaned)

        # Pre-Router dispatch
        if self.strategy is RoutingStrategy.SMART_SINGLE:
            return await self._run_single(
                cleaned, complexity, sys_prompt, matched_glossary, healthy, gen_id, on_update
            )

        if complexity is TextComplexity.SHORT and self.strategy is not RoutingStrategy.BOUNDED_WINDOW:
            fast_only = [p for p in healthy if p.tier is ProviderTier.FAST] or [healthy[0]]
            return await self._run_single(
                cleaned, complexity, sys_prompt, matched_glossary, fast_only, gen_id, on_update
            )

        if self.strategy is RoutingStrategy.BOUNDED_WINDOW:
            return await self._run_bounded_window(
                cleaned, complexity, sys_prompt, matched_glossary, healthy, gen_id, on_update
            )

        return await self._run_progressive(
            cleaned, complexity, sys_prompt, matched_glossary, healthy, gen_id, on_update
        )

    def _is_stale(self, gen_id: int) -> bool:
        return gen_id != self._generation_id

    def _spawn_provider_task(
        self,
        provider: BaseProvider,
        text: str,
        sys_prompt: str,
        glossary: dict[str, str],
        on_partial: StreamPartialCallback | None = None,
    ) -> asyncio.Task[TranslationCandidate]:
        if on_partial is not None and provider.supports_streaming:
            coro = provider.translate_stream(
                text,
                system_prompt=sys_prompt,
                glossary=glossary,
                on_partial=on_partial,
            )
        else:
            coro = provider.translate(text, system_prompt=sys_prompt, glossary=glossary)
        task = asyncio.create_task(coro)
        self._active_tasks.add(task)
        task.add_done_callback(self._active_tasks.discard)
        return task

    async def _run_single(
        self,
        text: str,
        complexity: TextComplexity,
        sys_prompt: str,
        glossary: dict[str, str],
        healthy: list[BaseProvider],
        gen_id: int,
        on_update: OnTranslationUpdate,
    ) -> RouterOutput | None:
        if complexity is TextComplexity.SHORT:
            ordered = sorted(healthy, key=lambda p: 0 if p.tier is ProviderTier.FAST else 1)
        else:
            ordered = sorted(healthy, key=lambda p: 0 if p.tier is ProviderTier.CONTEXT else 1)

        for provider in ordered:
            if self._is_stale(gen_id):
                return None

            partial_cb: StreamPartialCallback | None = None
            if provider.supports_streaming:
                stream_started = time.perf_counter()

                def _emit_partial(
                    partial_text: str,
                    prov_name: str = provider.name,
                    started_at: float = stream_started,
                ) -> None:
                    if self._is_stale(gen_id) or not partial_text:
                        return
                    on_update(
                        RouterOutput(
                            source_text=text,
                            translated_text=partial_text,
                            provider_name=prov_name,
                            strategy=self.strategy,
                            complexity=complexity,
                            generation_id=gen_id,
                            latency_ms=(time.perf_counter() - started_at) * 1000.0,
                            judge_score=0,
                            is_refinement=False,
                            is_partial=True,
                        )
                    )

                partial_cb = _emit_partial

            task = self._spawn_provider_task(
                provider, text, sys_prompt, glossary, on_partial=partial_cb
            )
            try:
                cand = await task
            except (ProviderError, asyncio.CancelledError) as exc:
                if isinstance(exc, asyncio.CancelledError) or self._is_stale(gen_id):
                    return None
                logger.warning("Provider '%s' failed: %s", provider.name, exc)
                continue

            if self._is_stale(gen_id):
                return None

            judged = self.judge.score_candidate(text, cand, glossary=glossary)
            output = RouterOutput(
                source_text=text,
                translated_text=cand.text,
                provider_name=cand.provider_name,
                strategy=self.strategy,
                complexity=complexity,
                generation_id=gen_id,
                latency_ms=cand.latency_ms,
                judge_score=judged.score,
                is_refinement=False,
            )
            self.context.record_turn(text, cand.text)
            on_update(output)
            return output
        return None

    async def _run_progressive(
        self,
        text: str,
        complexity: TextComplexity,
        sys_prompt: str,
        glossary: dict[str, str],
        healthy: list[BaseProvider],
        gen_id: int,
        on_update: OnTranslationUpdate,
    ) -> RouterOutput | None:
        fast_prov, strong_prov = self._select_fast_and_strong(healthy)
        if fast_prov is None:
            return None
        if strong_prov is None:
            return await self._run_single(
                text, complexity, sys_prompt, glossary, [fast_prov], gen_id, on_update
            )

        fast_task = self._spawn_provider_task(fast_prov, text, sys_prompt, glossary)
        strong_task = self._spawn_provider_task(strong_prov, text, sys_prompt, glossary)
        pending = {fast_task, strong_task}

        first_done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        if self._is_stale(gen_id):
            for t in pending:
                t.cancel()
            return None

        first_task = fast_task if fast_task in first_done else next(iter(first_done))
        pending = set(pending) | (first_done - {first_task})
        first_cand: TranslationCandidate | None = None
        try:
            first_cand = first_task.result()
        except (ProviderError, asyncio.CancelledError) as exc:
            if isinstance(exc, asyncio.CancelledError) or self._is_stale(gen_id):
                for t in pending:
                    t.cancel()
                return None
            logger.warning("First provider failed in progressive mode: %s", exc)

        # If strong LLM finished first with a valid result, emit immediately and cancel slow task
        if first_cand is not None and first_task is strong_task:
            for t in pending:
                t.cancel()
            judged = self.judge.score_candidate(text, first_cand, glossary=glossary)
            output = RouterOutput(
                source_text=text,
                translated_text=first_cand.text,
                provider_name=first_cand.provider_name,
                strategy=RoutingStrategy.PROGRESSIVE,
                complexity=complexity,
                generation_id=gen_id,
                latency_ms=first_cand.latency_ms,
                judge_score=judged.score,
                is_refinement=False,
            )
            self.context.record_turn(text, first_cand.text)
            on_update(output)
            return output

        first_output: RouterOutput | None = None
        if first_cand is not None:
            judged_fast = self.judge.score_candidate(text, first_cand, glossary=glossary)
            first_output = RouterOutput(
                source_text=text,
                translated_text=first_cand.text,
                provider_name=first_cand.provider_name,
                strategy=RoutingStrategy.PROGRESSIVE,
                complexity=complexity,
                generation_id=gen_id,
                latency_ms=first_cand.latency_ms,
                judge_score=judged_fast.score,
                is_refinement=False,
            )
            self.context.record_turn(text, first_cand.text)
            on_update(first_output)

        if not pending:
            return first_output

        remaining_task = next(iter(pending))
        try:
            second_cand = await remaining_task
        except (ProviderError, asyncio.CancelledError) as exc:
            if not isinstance(exc, asyncio.CancelledError):
                logger.warning("Second provider failed in progressive mode: %s", exc)
            return first_output

        if self._is_stale(gen_id):
            return None

        if first_cand is None:
            judged_sec = self.judge.score_candidate(text, second_cand, glossary=glossary)
            output = RouterOutput(
                source_text=text,
                translated_text=second_cand.text,
                provider_name=second_cand.provider_name,
                strategy=RoutingStrategy.PROGRESSIVE,
                complexity=complexity,
                generation_id=gen_id,
                latency_ms=second_cand.latency_ms,
                judge_score=judged_sec.score,
                is_refinement=False,
            )
            self.context.record_turn(text, second_cand.text)
            on_update(output)
            return output

        # Compare fast and strong outputs with Local Judge + 85% similarity rule
        winner, _ = self.judge.select_best(
            text,
            [first_cand, second_cand],
            glossary=glossary,
            is_short_text=(complexity is TextComplexity.SHORT),
        )
        similarity = fuzz.ratio(first_cand.text.lower(), second_cand.text.lower())
        if winner.candidate.provider_name == second_cand.provider_name and similarity < self._refinement_threshold:
            refined_output = RouterOutput(
                source_text=text,
                translated_text=second_cand.text,
                provider_name=second_cand.provider_name,
                strategy=RoutingStrategy.PROGRESSIVE,
                complexity=complexity,
                generation_id=gen_id,
                latency_ms=second_cand.latency_ms,
                judge_score=winner.score,
                is_refinement=True,
            )
            self.context.record_turn(text, second_cand.text)
            on_update(refined_output)
            return refined_output

        return first_output

    async def _run_bounded_window(
        self,
        text: str,
        complexity: TextComplexity,
        sys_prompt: str,
        glossary: dict[str, str],
        healthy: list[BaseProvider],
        gen_id: int,
        on_update: OnTranslationUpdate,
    ) -> RouterOutput | None:
        targets = healthy[:3]
        tasks = {self._spawn_provider_task(p, text, sys_prompt, glossary) for p in targets}
        candidates: list[TranslationCandidate] = []
        pending = set(tasks)

        while pending and not candidates:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            if self._is_stale(gen_id):
                for t in pending:
                    t.cancel()
                return None
            for t in done:
                try:
                    candidates.append(t.result())
                except (ProviderError, asyncio.CancelledError) as exc:
                    if not isinstance(exc, asyncio.CancelledError):
                        logger.warning("Provider failed in bounded window: %s", exc)

        if not candidates:
            return None

        # First valid reply arrived -> wait bounded patience window (150-200 ms) for others
        if pending:
            done_in_window, still_pending = await asyncio.wait(pending, timeout=self._bounded_window_s)
            for t in still_pending:
                t.cancel()
            if self._is_stale(gen_id):
                return None
            for t in done_in_window:
                try:
                    candidates.append(t.result())
                except (ProviderError, asyncio.CancelledError):
                    pass

        if self._is_stale(gen_id):
            return None

        winner, _ = self.judge.select_best(
            text,
            candidates,
            glossary=glossary,
            is_short_text=(complexity is TextComplexity.SHORT),
        )
        output = RouterOutput(
            source_text=text,
            translated_text=winner.candidate.text,
            provider_name=winner.candidate.provider_name,
            strategy=RoutingStrategy.BOUNDED_WINDOW,
            complexity=complexity,
            generation_id=gen_id,
            latency_ms=winner.candidate.latency_ms,
            judge_score=winner.score,
            is_refinement=False,
        )
        self.context.record_turn(text, winner.candidate.text)
        on_update(output)
        return output

    async def aclose(self) -> None:
        self.next_generation()
        for provider in self._providers:
            await provider.aclose()


def _is_safe_endpoint_url(url: str, *, allow_http_local: bool = True) -> bool:
    """Allow HTTPS endpoints, plus local HTTP for self-hosted servers (Ollama/vLLM)."""
    lowered = url.strip().lower()
    if lowered.startswith("https://"):
        return True
    if allow_http_local and (
        lowered.startswith("http://127.0.0.1")
        or lowered.startswith("http://localhost")
        or lowered.startswith("http://[::1]")
    ):
        return True
    return False


def build_providers_from_settings(
    provider_cfg: dict[str, dict] | None = None,
    *,
    target_lang: str = "TR",
    client: httpx.AsyncClient | None = None,
) -> list[BaseProvider]:
    """Instantiate configured providers from user_settings.json dictionary with .env fallback."""
    cfg = provider_cfg or {}
    providers: list[BaseProvider] = []

    def _sub(section: str) -> dict:
        val = cfg.get(section)
        return val if isinstance(val, dict) else {}

    def _pick(section: str, key: str, env_name: str, default: str = "") -> str:
        sec_val = str(_sub(section).get(key, "") or "").strip()
        if sec_val:
            return sec_val
        env_val = os.getenv(env_name, "").strip()
        return env_val if env_val else default

    deepl_key = _pick("deepl", "api_key", "DEEPL_API_KEY")
    if deepl_key:
        deepl_lang = (target_lang or "TR").split("-")[0].upper()
        providers.append(DeepLProvider(api_key=deepl_key, target_lang=deepl_lang, client=client))

    groq_key = _pick("groq", "api_key", "GROQ_API_KEY")
    if groq_key:
        groq_model = _pick("groq", "model", "GROQ_MODEL", "llama-3.1-8b-instant")
        providers.append(
            OpenAICompatibleProvider(
                api_key=groq_key,
                model=groq_model,
                base_url=GROQ_BASE_URL,
                name="groq",
                tier=ProviderTier.FAST,
                target_lang=target_lang,
                client=client,
            )
        )

    nim_key = _pick("nvidia_nim", "api_key", "NVIDIA_NIM_API_KEY")
    if nim_key:
        nim_base = _pick("nvidia_nim", "base_url", "NVIDIA_NIM_BASE_URL", NVIDIA_NIM_BASE_URL)
        if not _is_safe_endpoint_url(nim_base):
            logger.warning("Rejected unsafe NVIDIA NIM base_url; reverting to default HTTPS endpoint.")
            nim_base = NVIDIA_NIM_BASE_URL
        nim_fast_model = _pick("nvidia_nim", "fast_model", "NVIDIA_NIM_FAST_MODEL")
        nim_model = _pick(
            "nvidia_nim", "model", "NVIDIA_NIM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
        )

        def _nim_extra(model_name: str) -> dict[str, object] | None:
            if "nemotron" in model_name.lower():
                return {"chat_template_kwargs": {"enable_thinking": False}}
            return None

        if nim_fast_model:
            providers.append(
                OpenAICompatibleProvider(
                    api_key=nim_key,
                    model=nim_fast_model,
                    base_url=nim_base,
                    name="nvidia-nim-fast",
                    tier=ProviderTier.FAST,
                    target_lang=target_lang,
                    client=client,
                    extra_body=_nim_extra(nim_fast_model),
                )
            )
        providers.append(
            OpenAICompatibleProvider(
                api_key=nim_key,
                model=nim_model,
                base_url=nim_base,
                name="nvidia-nim",
                tier=ProviderTier.CONTEXT,
                target_lang=target_lang,
                client=client,
                extra_body=_nim_extra(nim_model),
            )
        )

    gemini_key = _pick("gemini", "api_key", "GEMINI_API_KEY")
    if gemini_key:
        gemini_model = _pick("gemini", "model", "GEMINI_MODEL", "gemini-2.0-flash")
        providers.append(
            GeminiProvider(
                api_key=gemini_key,
                model=gemini_model,
                target_lang=target_lang,
                client=client,
            )
        )

    openai_key = _pick("openai", "api_key", "OPENAI_API_KEY")
    if openai_key:
        openai_base = _pick("openai", "base_url", "OPENAI_BASE_URL", OPENAI_DEFAULT_BASE_URL)
        if not _is_safe_endpoint_url(openai_base):
            logger.warning("Rejected unsafe OpenAI-compatible base_url; reverting to default HTTPS endpoint.")
            openai_base = OPENAI_DEFAULT_BASE_URL
        openai_model = _pick("openai", "model", "OPENAI_MODEL", "gpt-4o-mini")
        providers.append(
            OpenAICompatibleProvider(
                api_key=openai_key,
                model=openai_model,
                base_url=openai_base,
                name="openai",
                tier=ProviderTier.CONTEXT,
                target_lang=target_lang,
                client=client,
            )
        )

    openrouter_key = _pick("openrouter", "api_key", "OPENROUTER_API_KEY")
    if openrouter_key:
        or_model = _pick("openrouter", "model", "OPENROUTER_MODEL", "google/gemini-2.0-flash-001")
        providers.append(
            OpenAICompatibleProvider(
                api_key=openrouter_key,
                model=or_model,
                base_url=OPENROUTER_BASE_URL,
                name="openrouter",
                tier=ProviderTier.CONTEXT,
                target_lang=target_lang,
                client=client,
            )
        )

    claude_key = (
        _pick("claude", "api_key", "CLAUDE_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY", "").strip()
    )
    if claude_key:
        claude_model = _pick("claude", "model", "CLAUDE_MODEL", "claude-3-5-haiku-latest")
        providers.append(
            ClaudeProvider(
                api_key=claude_key,
                model=claude_model,
                target_lang=target_lang,
                client=client,
            )
        )

    ollama_cfg = _sub("ollama")
    if "enabled" in ollama_cfg:
        ollama_enabled = bool(ollama_cfg.get("enabled"))
    else:
        ollama_enabled = os.getenv("OLLAMA_ENABLED", "").strip().lower() in ("1", "true", "yes")
    if ollama_enabled:
        ollama_url = _pick("ollama", "base_url", "OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        if not _is_safe_endpoint_url(ollama_url, allow_http_local=True):
            logger.warning("Rejected non-local HTTP Ollama URL; reverting to http://127.0.0.1:11434.")
            ollama_url = "http://127.0.0.1:11434"
        ollama_model = _pick("ollama", "model", "OLLAMA_MODEL", "llama3.1:8b")
        ollama_keep_alive = _pick(
            "ollama", "keep_alive", "OLLAMA_KEEP_ALIVE", DEFAULT_OLLAMA_KEEP_ALIVE
        )
        if "stream" in ollama_cfg and ollama_cfg["stream"] is not None:
            ollama_stream = bool(ollama_cfg.get("stream"))
        else:
            ollama_stream = os.getenv("OLLAMA_STREAM", "true").strip().lower() not in (
                "0",
                "false",
                "no",
            )
        providers.append(
            OllamaProvider(
                model=ollama_model,
                base_url=ollama_url,
                target_lang=target_lang,
                keep_alive=ollama_keep_alive,
                stream_enabled=ollama_stream,
                client=client,
            )
        )

    return providers


def build_providers_from_env(
    client: httpx.AsyncClient | None = None,
) -> list[BaseProvider]:
    """Discover configured providers from environment variables / .env file."""
    return build_providers_from_settings(None, client=client)
