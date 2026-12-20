"""BaseProvider interface, shared httpx connection pool, output cleaner, and Circuit Breaker metrics."""
from __future__ import annotations

import logging
import re
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import httpx

logger = logging.getLogger(__name__)

CIRCUIT_BREAKER_COOLDOWN_S = 60.0
CIRCUIT_BREAKER_MAX_CONSECUTIVE_ERRORS = 2
CIRCUIT_BREAKER_WINDOW = 5
CIRCUIT_BREAKER_MAX_AVG_LATENCY_MS = 1500.0
DEFAULT_TIMEOUT_S = 6.0

_CODE_FENCE_RE = re.compile(r"^```(?:\w+)?\s*(.*?)\s*```$", re.DOTALL)
_LEADING_PREFIX_RE = re.compile(
    r"^(?:işte\s+çeviri(?:niz|si)?|çeviri(?:si)?|türkçe(?:\s+çeviri(?:si)?)?|"
    r"translation|translated\s+text|target|output|yanıt)\s*[:\-–—]\s*",
    re.IGNORECASE,
)
_PARTIAL_PREFIX_PENDING_RE = re.compile(
    r"^(?:işte(?:\s+çeviri(?:niz|si)?)?|çeviri(?:si)?|türkçe(?:\s+çeviri(?:si)?)?|"
    r"translation|translated(?:\s+text)?|target|output|yanıt)\s*[:\-–—]?$",
    re.IGNORECASE,
)
_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ('"', '"'),
    ("“", "”"),
    ("'", "'"),
    ("«", "»"),
)
_OPENING_QUOTES = frozenset(open_q for open_q, _ in _QUOTE_PAIRS)


def clean_llm_subtitle_output(
    raw_output: str,
    source_text: str = "",
    *,
    partial: bool = False,
) -> str:
    """Strip common local-LLM prefixes, markdown fences, and hallucinated outer quotes."""
    if not raw_output:
        return ""

    cleaned = raw_output.strip()
    if not cleaned:
        return ""

    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    if partial and _PARTIAL_PREFIX_PENDING_RE.match(cleaned):
        return ""

    cleaned = _LEADING_PREFIX_RE.sub("", cleaned, count=1).strip()
    if not cleaned:
        return ""

    src_stripped = source_text.strip()
    src_is_quoted = bool(src_stripped) and src_stripped[0] in _OPENING_QUOTES

    if not src_is_quoted:
        if partial:
            if cleaned[0] in ('"', "“", "«"):
                cleaned = cleaned[1:].lstrip()
            if len(cleaned) >= 2 and cleaned[-1] in ('"', "”", "»") and raw_output.strip()[0] in ('"', "“", "«"):
                cleaned = cleaned[:-1].rstrip()
        else:
            for open_q, close_q in _QUOTE_PAIRS:
                if len(cleaned) >= 2 and cleaned.startswith(open_q) and cleaned.endswith(close_q):
                    cleaned = cleaned[len(open_q) : -len(close_q)].strip()
                    break

    return cleaned


class ProviderTier(str, Enum):
    FAST = "fast"        # DeepL, Groq, fast NIM / Flash models
    CONTEXT = "context"  # Contextual LLMs (Gemini, Claude, OpenAI, strong NIM, Ollama)


class ProviderError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class TranslationCandidate:
    provider_name: str
    tier: ProviderTier
    text: str
    latency_ms: float


StreamPartialCallback = Callable[[str], None]


class BaseProvider(ABC):
    """Abstract asynchronous translation provider with built-in Circuit Breaker tracking."""

    def __init__(
        self,
        name: str,
        tier: ProviderTier = ProviderTier.CONTEXT,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_consecutive_errors: int = CIRCUIT_BREAKER_MAX_CONSECUTIVE_ERRORS,
        max_avg_latency_ms: float = CIRCUIT_BREAKER_MAX_AVG_LATENCY_MS,
        cooldown_s: float = CIRCUIT_BREAKER_COOLDOWN_S,
    ) -> None:
        self.name = name
        self.tier = tier
        self._external_client = client is not None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=3.0),
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )
        self._max_consecutive_errors = max_consecutive_errors
        self._max_avg_latency_ms = max_avg_latency_ms
        self._cooldown_s = cooldown_s

        self._consecutive_errors = 0
        self._recent_latencies_ms: deque[float] = deque(maxlen=CIRCUIT_BREAKER_WINDOW)
        self._circuit_open_until = 0.0

    @property
    def supports_streaming(self) -> bool:
        return False

    @property
    def average_latency_ms(self) -> float:
        if not self._recent_latencies_ms:
            return 0.0
        return sum(self._recent_latencies_ms) / len(self._recent_latencies_ms)

    def is_healthy(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        return current >= self._circuit_open_until

    def circuit_remaining_s(self, now: float | None = None) -> float:
        current = time.monotonic() if now is None else now
        return max(0.0, self._circuit_open_until - current)

    def record_success(self, latency_ms: float, now: float | None = None) -> None:
        current = time.monotonic() if now is None else now
        self._consecutive_errors = 0
        self._recent_latencies_ms.append(latency_ms)
        if (
            len(self._recent_latencies_ms) >= CIRCUIT_BREAKER_WINDOW
            and self.average_latency_ms > self._max_avg_latency_ms
        ):
            self._trip_circuit(
                f"avg latency {self.average_latency_ms:.0f}ms > {self._max_avg_latency_ms:.0f}ms",
                current,
            )

    def record_failure(self, reason: str = "", now: float | None = None) -> None:
        current = time.monotonic() if now is None else now
        self._consecutive_errors += 1
        if self._consecutive_errors >= self._max_consecutive_errors:
            self._trip_circuit(
                f"{self._consecutive_errors} consecutive errors ({reason})",
                current,
            )

    def _trip_circuit(self, reason: str, now: float) -> None:
        self._circuit_open_until = now + self._cooldown_s
        self._consecutive_errors = 0
        self._recent_latencies_ms.clear()
        logger.warning(
            "Circuit Breaker tripped for provider '%s' (%s). Disabled for %.0fs.",
            self.name, reason, self._cooldown_s,
        )

    async def translate(
        self,
        text: str,
        system_prompt: str = "",
        glossary: dict[str, str] | None = None,
    ) -> TranslationCandidate:
        return await self._execute_with_circuit_breaker(
            text=text,
            system_prompt=system_prompt,
            glossary=glossary,
            on_partial=None,
        )

    async def translate_stream(
        self,
        text: str,
        system_prompt: str = "",
        glossary: dict[str, str] | None = None,
        on_partial: StreamPartialCallback | None = None,
    ) -> TranslationCandidate:
        """Stream partial translations when supported; falls back cleanly to non-streaming otherwise."""
        use_stream = self.supports_streaming and on_partial is not None
        return await self._execute_with_circuit_breaker(
            text=text,
            system_prompt=system_prompt,
            glossary=glossary,
            on_partial=on_partial if use_stream else None,
        )

    async def _execute_with_circuit_breaker(
        self,
        *,
        text: str,
        system_prompt: str,
        glossary: dict[str, str] | None,
        on_partial: StreamPartialCallback | None,
    ) -> TranslationCandidate:
        if not self.is_healthy():
            raise ProviderError(
                f"Provider '{self.name}' circuit breaker is open ({self.circuit_remaining_s():.0f}s left)."
            )
        started = time.perf_counter()
        try:
            if on_partial is not None:
                translated = await self._do_translate_stream(
                    text,
                    system_prompt=system_prompt,
                    glossary=glossary,
                    on_partial=on_partial,
                )
            else:
                translated = await self._do_translate(
                    text,
                    system_prompt=system_prompt,
                    glossary=glossary,
                )
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            self.record_failure(f"HTTP {code}")
            raise ProviderError(f"{self.name} HTTP {code}", status_code=code) from exc
        except (httpx.HTTPError, ProviderError) as exc:
            self.record_failure(str(exc))
            if isinstance(exc, ProviderError):
                raise
            raise ProviderError(f"{self.name} network error: {exc}") from exc

        cleaned = translated.strip()
        if not cleaned:
            self.record_failure("empty response")
            raise ProviderError(f"{self.name} returned an empty translation.")

        latency_ms = (time.perf_counter() - started) * 1000.0
        self.record_success(latency_ms)
        return TranslationCandidate(
            provider_name=self.name,
            tier=self.tier,
            text=cleaned,
            latency_ms=latency_ms,
        )

    @abstractmethod
    async def _do_translate(
        self,
        text: str,
        system_prompt: str = "",
        glossary: dict[str, str] | None = None,
    ) -> str:
        """Perform the provider-specific HTTP call and return raw translated string."""

    async def _do_translate_stream(
        self,
        text: str,
        system_prompt: str = "",
        glossary: dict[str, str] | None = None,
        on_partial: StreamPartialCallback | None = None,
    ) -> str:
        """Optional streaming override; defaults to single-shot _do_translate."""
        return await self._do_translate(text, system_prompt=system_prompt, glossary=glossary)

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()
