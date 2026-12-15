"""OpenAI-compatible provider supporting OpenAI, NVIDIA NIM, Groq, and OpenRouter."""
from __future__ import annotations

import httpx

from providers.base import BaseProvider, ProviderError, ProviderTier

OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
NVIDIA_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class OpenAICompatibleProvider(BaseProvider):
    """Universal chat/completions client for OpenAI, NVIDIA NIM, Groq, and OpenRouter."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = OPENAI_DEFAULT_BASE_URL,
        name: str = "openai",
        tier: ProviderTier = ProviderTier.CONTEXT,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 6.0,
        extra_body: dict[str, object] | None = None,
    ) -> None:
        super().__init__(name=name, tier=tier, client=client, timeout_s=timeout_s)
        if not api_key or not api_key.strip():
            raise ValueError(f"API key is required for provider '{name}'.")
        self._api_key = api_key.strip()
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._extra_body = dict(extra_body) if extra_body else {}

    async def _do_translate(
        self,
        text: str,
        system_prompt: str = "",
        glossary: dict[str, str] | None = None,
    ) -> str:
        if "riva-translate" in self.model.lower():
            sys_msg = "en-tr"
        else:
            sys_msg = system_prompt or (
                "Sen profesyonel bir altyazı çevirmenisin. Metni doğal Türkçeye çevir; sadece çeviriyi yaz."
            )
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": text},
            ],
            "temperature": 0.2,
            "max_tokens": 256,
        }
        if self._extra_body:
            payload.update(self._extra_body)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        resp = await self._client.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=headers,
        )
        resp.raise_for_status()
        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"{self.name}: unexpected response format") from exc
        if not isinstance(content, str):
            raise ProviderError(f"{self.name}: empty message content")
        return content


# Backwards-compatible alias
OpenAIProvider = OpenAICompatibleProvider
