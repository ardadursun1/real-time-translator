"""Local Ollama LLM translation provider with VRAM keep-alive, few-shot anchoring, and NDJSON streaming."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from urllib.parse import urlparse

import httpx

from providers.base import (
    BaseProvider,
    ProviderError,
    ProviderTier,
    StreamPartialCallback,
    build_default_subtitle_system_prompt,
    clean_llm_subtitle_output,
    frame_subtitle_user_message,
)

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_KEEP_ALIVE = "15m"
OLLAMA_MAX_AVG_LATENCY_MS = 4500.0
DEFAULT_TAGS_TIMEOUT_S = 1.8
DEFAULT_UNLOAD_TIMEOUT_S = 3.0

DEFAULT_OLLAMA_OPTIONS: dict[str, object] = {
    "temperature": 0.15,
    "top_p": 0.85,
    "num_ctx": 1024,
    "num_predict": 128,
    "repeat_penalty": 1.08,
}

DEFAULT_OLLAMA_SYSTEM_PROMPT = build_default_subtitle_system_prompt("tr")

# Compact 2-turn few-shot anchors (Question + Imperative Identity) to stop 3B-4B models from answering
_FEW_SHOT_ANCHORS_BY_LANG: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {
    "tr": (
        ("<subtitle>Where is your address?</subtitle>", "Adresin nerede?"),
        ("<subtitle>Tell me who you are.</subtitle>", "Bana kim olduğunu söyle."),
    ),
    "de": (
        ("<subtitle>Where is your address?</subtitle>", "Wo ist deine Adresse?"),
        ("<subtitle>Tell me who you are.</subtitle>", "Sag mir, wer du bist."),
    ),
    "fr": (
        ("<subtitle>Where is your address?</subtitle>", "Où est ton adresse ?"),
        ("<subtitle>Tell me who you are.</subtitle>", "Dis-moi qui tu es."),
    ),
    "es": (
        ("<subtitle>Where is your address?</subtitle>", "¿Cuál es tu dirección?"),
        ("<subtitle>Tell me who you are.</subtitle>", "Dime quién eres."),
    ),
    "en": (
        ("<subtitle>¿Dónde está tu dirección?</subtitle>", "Where is your address?"),
        ("<subtitle>Dime quién eres.</subtitle>", "Tell me who you are."),
    ),
    "ru": (
        ("<subtitle>Where is your address?</subtitle>", "Где твой адрес?"),
        ("<subtitle>Tell me who you are.</subtitle>", "Скажи мне, кто ты."),
    ),
    "it": (
        ("<subtitle>Where is your address?</subtitle>", "Dov'è il tuo indirizzo?"),
        ("<subtitle>Tell me who you are.</subtitle>", "Dimmi chi sei."),
    ),
    "pt": (
        ("<subtitle>Where is your address?</subtitle>", "Onde fica o seu endereço?"),
        ("<subtitle>Tell me who you are.</subtitle>", "Diga-me quem você é."),
    ),
}

_KEEP_ALIVE_RE = re.compile(r"^(?:-1|0|\d+(?:ms|s|m|h))$", re.IGNORECASE)


def normalize_ollama_keep_alive(value: str | int | None) -> str:
    """Validate Ollama duration strings (e.g. '15m', '5m', '30m', '0', '-1') with safe '15m' fallback."""
    if value is None:
        return DEFAULT_OLLAMA_KEEP_ALIVE
    raw = str(value).strip()
    if not raw:
        return DEFAULT_OLLAMA_KEEP_ALIVE
    if raw.isdigit():
        return f"{raw}s" if raw != "0" else "0"
    if _KEEP_ALIVE_RE.match(raw):
        return raw.lower()
    return DEFAULT_OLLAMA_KEEP_ALIVE


def _is_safe_ollama_url(url: str) -> bool:
    """Allow HTTPS or loopback HTTP endpoints for local Ollama servers."""
    cleaned = (url or "").strip()
    if not cleaned:
        return False
    parsed = urlparse(cleaned)
    if parsed.scheme == "https" and bool(parsed.netloc):
        return True
    if parsed.scheme == "http" and (parsed.hostname or "").lower() in ("127.0.0.1", "localhost", "::1"):
        return True
    return False


def parse_ollama_tags_response(payload: object) -> list[str]:
    """Extract deduplicated model names from Ollama's GET /api/tags JSON payload."""
    if not isinstance(payload, dict):
        return []
    raw_models = payload.get("models")
    if not isinstance(raw_models, list):
        return []
    seen: set[str] = set()
    names: list[str] = []
    for entry in raw_models:
        if not isinstance(entry, dict):
            continue
        raw_name = entry.get("name") or entry.get("model")
        if not isinstance(raw_name, str):
            continue
        clean_name = raw_name.strip()
        if clean_name and clean_name not in seen:
            seen.add(clean_name)
            names.append(clean_name)
    return names


async def fetch_ollama_models(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    *,
    timeout_s: float = DEFAULT_TAGS_TIMEOUT_S,
    client: httpx.AsyncClient | None = None,
) -> list[str]:
    """Asynchronously list installed Ollama models via /api/tags; returns [] silently if offline."""
    clean_base = (base_url or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
    if not _is_safe_ollama_url(clean_base):
        logger.debug("Skipped /api/tags probe for unsafe URL: %s", clean_base)
        return []

    timeout = httpx.Timeout(timeout_s, connect=min(1.2, timeout_s))
    try:
        if client is not None:
            resp = await client.get(f"{clean_base}/api/tags", timeout=timeout)
        else:
            async with httpx.AsyncClient(timeout=timeout) as temp_client:
                resp = await temp_client.get(f"{clean_base}/api/tags")
        resp.raise_for_status()
        return parse_ollama_tags_response(resp.json())
    except (httpx.HTTPError, OSError, ValueError) as exc:
        logger.debug("Ollama /api/tags unavailable at %s: %s", clean_base, exc)
        return []


def fetch_ollama_models_sync(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    *,
    timeout_s: float = DEFAULT_TAGS_TIMEOUT_S,
) -> list[str]:
    """Thread-worker helper to query /api/tags without blocking the Qt GUI thread."""
    clean_base = (base_url or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
    if not _is_safe_ollama_url(clean_base):
        return []
    timeout = httpx.Timeout(timeout_s, connect=min(1.2, timeout_s))
    try:
        with httpx.Client(timeout=timeout) as sync_client:
            resp = sync_client.get(f"{clean_base}/api/tags")
            resp.raise_for_status()
            return parse_ollama_tags_response(resp.json())
    except (httpx.HTTPError, OSError, ValueError) as exc:
        logger.debug("Sync Ollama /api/tags probe failed at %s: %s", clean_base, exc)
        return []


async def unload_ollama_model(
    model: str,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    *,
    timeout_s: float = DEFAULT_UNLOAD_TIMEOUT_S,
    client: httpx.AsyncClient | None = None,
) -> bool:
    """Evict a previously loaded Ollama model from VRAM via keep_alive=0."""
    clean_model = (model or "").strip()
    clean_base = (base_url or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
    if not clean_model or not _is_safe_ollama_url(clean_base):
        return False

    payload = {
        "model": clean_model,
        "messages": [],
        "keep_alive": 0,
        "stream": False,
    }
    timeout = httpx.Timeout(timeout_s, connect=min(1.5, timeout_s))
    try:
        if client is not None:
            resp = await client.post(f"{clean_base}/api/chat", json=payload, timeout=timeout)
        else:
            async with httpx.AsyncClient(timeout=timeout) as temp_client:
                resp = await temp_client.post(f"{clean_base}/api/chat", json=payload)
        resp.raise_for_status()
        logger.info("Unloaded previous Ollama model '%s' from VRAM (keep_alive=0).", clean_model)
        return True
    except (httpx.HTTPError, OSError, ValueError) as exc:
        logger.debug("Could not unload Ollama model '%s': %s", clean_model, exc)
        return False


def schedule_ollama_vram_unload_if_changed(
    old_providers_cfg: dict[str, dict] | None,
    new_providers_cfg: dict[str, dict] | None,
    bg_tasks: set[asyncio.Task] | None = None,
    *,
    client: httpx.AsyncClient | None = None,
) -> asyncio.Task[bool] | None:
    """Fire-and-forget VRAM eviction when the user switches Ollama models or disables Ollama."""
    old_sec = (old_providers_cfg or {}).get("ollama")
    new_sec = (new_providers_cfg or {}).get("ollama")
    if not isinstance(old_sec, dict) or not isinstance(new_sec, dict):
        return None

    old_model = str(old_sec.get("model", "") or "").strip()
    new_model = str(new_sec.get("model", "") or "").strip()
    old_enabled = bool(old_sec.get("enabled", False))
    new_enabled = bool(new_sec.get("enabled", False))
    old_url = str(old_sec.get("base_url", DEFAULT_OLLAMA_BASE_URL) or "").strip() or DEFAULT_OLLAMA_BASE_URL

    model_switched = bool(old_model and new_model and old_model != new_model and (old_enabled or new_enabled))
    disabled_after_use = bool(old_model and old_enabled and not new_enabled)
    if not (model_switched or disabled_after_use):
        return None

    task = asyncio.create_task(unload_ollama_model(old_model, old_url, client=client))
    if bg_tasks is not None:
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)
    return task


def build_ollama_few_shot_messages(target_lang: str = "tr") -> list[dict[str, str]]:
    """Return 2 ultra-short user/assistant translation turns anchored to target_lang."""
    base_code = (target_lang or "tr").strip().lower().split("-")[0]
    pairs = _FEW_SHOT_ANCHORS_BY_LANG.get(base_code)
    if not pairs:
        return []
    messages: list[dict[str, str]] = []
    for user_ex, assistant_ex in pairs:
        messages.append({"role": "user", "content": user_ex})
        messages.append({"role": "assistant", "content": assistant_ex})
    return messages


class OllamaProvider(BaseProvider):
    """Native /api/chat client optimized for low-latency 3B-8B local subtitle models."""

    def __init__(
        self,
        model: str = "llama3.1:8b",
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        name: str = "ollama",
        tier: ProviderTier = ProviderTier.CONTEXT,
        target_lang: str = "tr",
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 12.0,
        keep_alive: str = DEFAULT_OLLAMA_KEEP_ALIVE,
        stream_enabled: bool = True,
        options: dict[str, object] | None = None,
        max_avg_latency_ms: float = OLLAMA_MAX_AVG_LATENCY_MS,
    ) -> None:
        super().__init__(
            name=name,
            tier=tier,
            client=client,
            timeout_s=timeout_s,
            max_avg_latency_ms=max_avg_latency_ms,
            target_lang=target_lang,
        )
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.keep_alive = normalize_ollama_keep_alive(keep_alive)
        self.stream_enabled = bool(stream_enabled)
        merged_opts = dict(DEFAULT_OLLAMA_OPTIONS)
        if options:
            merged_opts.update(options)
        self.options = merged_opts

    @property
    def supports_streaming(self) -> bool:
        return self.stream_enabled

    def _build_payload(self, text: str, system_prompt: str, *, stream: bool) -> dict[str, object]:
        sys_msg = (
            system_prompt.strip()
            if system_prompt
            else build_default_subtitle_system_prompt(self.target_lang)
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_msg},
            *build_ollama_few_shot_messages(self.target_lang),
            {"role": "user", "content": frame_subtitle_user_message(text, self.target_lang)},
        ]
        return {
            "model": self.model,
            "stream": stream,
            "keep_alive": self.keep_alive,
            "messages": messages,
            "options": dict(self.options),
        }

    async def _do_translate(
        self,
        text: str,
        system_prompt: str = "",
        glossary: dict[str, str] | None = None,
    ) -> str:
        payload = self._build_payload(text, system_prompt, stream=False)
        resp = await self._client.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and isinstance(data.get("error"), str) and data["error"]:
            raise ProviderError(f"ollama: {data['error']}")
        try:
            raw_content = str(data["message"]["content"])
        except (KeyError, TypeError) as exc:
            raise ProviderError("ollama: unexpected response format") from exc
        return clean_llm_subtitle_output(raw_content, source_text=text, partial=False)

    async def _do_translate_stream(
        self,
        text: str,
        system_prompt: str = "",
        glossary: dict[str, str] | None = None,
        on_partial: StreamPartialCallback | None = None,
    ) -> str:
        payload = self._build_payload(text, system_prompt, stream=True)
        chunks: list[str] = []
        saw_done = False

        async with self._client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    packet = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ProviderError("ollama: malformed NDJSON stream chunk") from exc
                if not isinstance(packet, dict):
                    raise ProviderError("ollama: unexpected stream packet type")
                if isinstance(packet.get("error"), str) and packet["error"]:
                    raise ProviderError(f"ollama: {packet['error']}")

                msg = packet.get("message")
                if isinstance(msg, dict):
                    piece = msg.get("content")
                    if isinstance(piece, str) and piece:
                        chunks.append(piece)
                        if on_partial is not None:
                            preview = clean_llm_subtitle_output(
                                "".join(chunks), source_text=text, partial=True
                            )
                            if preview:
                                on_partial(preview)

                if packet.get("done") is True:
                    saw_done = True
                    break

        if not saw_done:
            raise ProviderError("ollama: stream terminated before done=true")

        return clean_llm_subtitle_output("".join(chunks), source_text=text, partial=False)
