"""Anthropic Claude Messages API provider."""
from __future__ import annotations

import httpx

from providers.base import BaseProvider, ProviderError, ProviderTier, clean_llm_subtitle_output

CLAUDE_MESSAGES_URL = "https://api.anthropic.com/v1/messages"


class ClaudeProvider(BaseProvider):
    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-5-haiku-latest",
        name: str = "claude",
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
            raise ValueError("Claude API key is required.")
        self._api_key = api_key.strip()
        self.model = model

    async def _do_translate(
        self,
        text: str,
        system_prompt: str = "",
        glossary: dict[str, str] | None = None,
    ) -> str:
        sys_msg = system_prompt.strip() if system_prompt else self.default_system_prompt()
        payload = {
            "model": self.model,
            "max_tokens": 256,
            "temperature": 0.2,
            "system": sys_msg,
            "messages": [{"role": "user", "content": self.frame_user_message(text)}],
        }
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        resp = await self._client.post(CLAUDE_MESSAGES_URL, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        try:
            blocks = data["content"]
            raw = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))
            return clean_llm_subtitle_output(raw, source_text=text)
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("claude: unexpected response format") from exc
