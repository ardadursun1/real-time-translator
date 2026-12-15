"""Local Ollama LLM translation provider."""
from __future__ import annotations

import httpx

from providers.base import BaseProvider, ProviderError, ProviderTier

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"


class OllamaProvider(BaseProvider):
    def __init__(
        self,
        model: str = "llama3.1:8b",
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        name: str = "ollama",
        tier: ProviderTier = ProviderTier.CONTEXT,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 8.0,
    ) -> None:
        super().__init__(name=name, tier=tier, client=client, timeout_s=timeout_s)
        self.model = model
        self.base_url = base_url.rstrip("/")

    async def _do_translate(
        self,
        text: str,
        system_prompt: str = "",
        glossary: dict[str, str] | None = None,
    ) -> str:
        sys_msg = system_prompt or (
            "Sen profesyonel bir altyazı çevirmenisin. Metni doğal Türkçeye çevir; sadece çeviriyi yaz."
        )
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": text},
            ],
            "options": {"temperature": 0.2},
        }
        resp = await self._client.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        try:
            return str(data["message"]["content"])
        except (KeyError, TypeError) as exc:
            raise ProviderError("ollama: unexpected response format") from exc
