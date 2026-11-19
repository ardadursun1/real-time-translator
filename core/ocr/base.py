from __future__ import annotations

import re
from abc import ABC, abstractmethod

import numpy as np

_NOISE_CHARS = "|_~¦`"
_NOISE_TOKEN = re.compile(rf"^[{re.escape(_NOISE_CHARS)}]+$")
_HYPHENATED_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
_WHITESPACE = re.compile(r"\s+")


def sanitize_text(raw: str) -> str:
    """Join wrapped subtitle lines into one line and drop stray OCR noise symbols."""
    if not raw:
        return ""
    text = _HYPHENATED_BREAK.sub(r"\1\2", raw)
    tokens = []
    for token in _WHITESPACE.split(text):
        if not token or _NOISE_TOKEN.match(token):
            continue
        tokens.append(token.strip(_NOISE_CHARS))
    return " ".join(t for t in tokens if t)


class BaseOCR(ABC):
    """Common interface for all OCR engines."""

    name: str = "base"

    async def extract_text(self, image: np.ndarray) -> str:
        """Recognize text in a preprocessed grayscale image and return sanitized text."""
        if image is None or image.size == 0:
            return ""
        return sanitize_text(await self._recognize(image))

    @abstractmethod
    async def _recognize(self, image: np.ndarray) -> str:
        """Return raw recognized text; lines separated by '\\n'."""

    def close(self) -> None:
        """Release engine resources (optional)."""
