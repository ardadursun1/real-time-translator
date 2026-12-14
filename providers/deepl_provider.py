"""DeepL REST API v2 fast machine translation provider."""
from __future__ import annotations

import httpx

from providers.base import BaseProvider, ProviderError, ProviderTier

DEEPL_FREE_URL = "https://api-free.deepl.com/v2/translate"
DEEPL_PRO_URL = "https://api.deepl.com/v2/translate"


class DeepLProvider(BaseProvider):
    def __init__(
        self,
        api_key: str,
        target_lang: str = "TR",
        name: str = "deepl",
        tier: ProviderTier = ProviderTier.FAST,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 4.0,
    ) -> None:
        super().__init__(name=name, tier=tier, client=client, timeout_s=timeout_s)
        if not api_key or not api_key.strip():
            raise ValueError("DeepL API key is required.")
        self._api_key = api_key.strip()
        self.target_lang = target_lang.upper()
        self._endpoint = DEEPL_FREE_URL if self._api_key.endswith(":fx") else DEEPL_PRO_URL

    async def _do_translate(
        self,
        text: str,
        system_prompt: str = "",
        glossary: dict[str, str] | None = None,
    ) -> str:
        payload = {
            "text": [text],
            "target_lang": self.target_lang,
        }
        headers = {
            "Authorization": f"DeepL-Auth-Key {self._api_key}",
            "Content-Type": "application/json",
        }
        resp = await self._client.post(self._endpoint, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        try:
            return str(data["translations"][0]["text"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("deepl: unexpected response format") from exc
