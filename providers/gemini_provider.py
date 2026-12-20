"""Google Gemini API provider (generateContent)."""
from __future__ import annotations

import httpx

from providers.base import BaseProvider, ProviderError, ProviderTier, clean_llm_subtitle_output

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiProvider(BaseProvider):
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        name: str = "gemini",
        tier: ProviderTier = ProviderTier.CONTEXT,
        target_lang: str = "tr",
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 6.0,
    ) -> None:
        super().__init__(
            name=name,
            tier=tier,
            client=client,
            timeout_s=timeout_s,
            target_lang=target_lang,
        )
        if not api_key or not api_key.strip():
            raise ValueError("Gemini API key is required.")
        self._api_key = api_key.strip()
        self.model = model

    async def _do_translate(
        self,
        text: str,
        system_prompt: str = "",
        glossary: dict[str, str] | None = None,
    ) -> str:
        sys_msg = system_prompt.strip() if system_prompt else self.default_system_prompt()
        url = f"{GEMINI_API_BASE}/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": sys_msg}]},
            "contents": [{"role": "user", "parts": [{"text": self.frame_user_message(text)}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 256},
        }
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        resp = await self._client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        try:
            parts = data["candidates"][0]["content"]["parts"]
            raw = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
            return clean_llm_subtitle_output(raw, source_text=text)
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("gemini: unexpected response structure") from exc
