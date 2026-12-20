from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod

import numpy as np

logger = logging.getLogger(__name__)

_FRAME_NOISE_CHARS = "|_~¦`■□▪▫▬▲▼◄►◆◇○●─━│┃┌┐└┘├┤┬┴┼═║╔╗╚╝╠╣╦╩╬•·¬¯¤§¨´¸"
_NOISE_TOKEN = re.compile(rf"^[{re.escape(_FRAME_NOISE_CHARS)}]+$")
_LEADING_EDGE_PUNCT_TOKEN = re.compile(r"^[,.:;!?'\"^*+/\\=-]+$")
_TRAILING_EDGE_PUNCT_TOKEN = re.compile(r"^[,.:;'\"^*+/\\=-]+$")
_ELLIPSIS_TOKEN = re.compile(r"^(?:\.{3}|…)$")
_HYPHENATED_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
_WHITESPACE = re.compile(r"\s+")
_BRACKETED_KEY_RE = re.compile(r"^[\[(<][A-Za-z0-9]{1,4}[\])>][.!?]?$")

_DIALOGUE_PUNCT = frozenset(".,!?'’\"“”«»‹›-—–…:;()[]/%+&¿¡$€£¥₺#°")
_SINGLE_DIGIT_ALLOWED_PUNCT = frozenset("+-#%$€£¥₺.,")


def _is_word_char(ch: str) -> bool:
    return ch.isalpha() or ch.isdecimal()


def _is_cjk_ideograph(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xAC00 <= code <= 0xD7AF
    )


def sanitize_text(raw: str) -> str:
    """Join wrapped subtitle lines into one line and trim OCR border/frame artifacts."""
    if not raw:
        return ""
    text = _HYPHENATED_BREAK.sub(r"\1\2", raw)
    tokens: list[str] = []
    for raw_tok in _WHITESPACE.split(text):
        if not raw_tok or _NOISE_TOKEN.match(raw_tok):
            continue
        cleaned_tok = raw_tok.strip(_FRAME_NOISE_CHARS)
        if cleaned_tok:
            tokens.append(cleaned_tok)

    # Trim isolated stray edge punctuation tokens (e.g. ". Hello ," or ": Wait! -")
    while (
        tokens
        and not _ELLIPSIS_TOKEN.match(tokens[0])
        and _LEADING_EDGE_PUNCT_TOKEN.match(tokens[0])
    ):
        tokens.pop(0)
    while (
        tokens
        and not _ELLIPSIS_TOKEN.match(tokens[-1])
        and _TRAILING_EDGE_PUNCT_TOKEN.match(tokens[-1])
    ):
        tokens.pop()

    return " ".join(tokens)


def filter_ocr_garbage(text: str) -> str:
    """Deterministically drop non-linguistic OCR noise while keeping short valid dialogue & UI prompts."""
    if not text:
        return ""
    cleaned = text.strip()
    if not cleaned:
        return ""

    if _BRACKETED_KEY_RE.match(cleaned):
        return cleaned

    non_space = [ch for ch in cleaned if not ch.isspace()]
    if not non_space:
        return ""

    word_chars = [ch for ch in non_space if _is_word_char(ch)]
    alnum_count = len(word_chars)
    if alnum_count == 0:
        return ""

    weird_count = sum(
        1 for ch in non_space if not _is_word_char(ch) and ch not in _DIALOGUE_PUNCT
    )

    if alnum_count == 1:
        only_char = word_chars[0]
        if only_char.isdecimal():
            other_ok = all(
                _is_word_char(ch) or ch in _SINGLE_DIGIT_ALLOWED_PUNCT for ch in non_space
            )
            return cleaned if (other_ok and len(non_space) <= 4) else ""
        if _is_cjk_ideograph(only_char) and weird_count == 0 and len(non_space) <= 3:
            return cleaned
        return ""

    # Reject readings dominated by non-dialogue symbols or excessive punctuation padding
    total_non_space = len(non_space)
    if alnum_count <= 2 and weird_count > 0:
        return ""
    if weird_count >= alnum_count or (weird_count / total_non_space) > 0.25:
        return ""

    min_alnum_ratio = 0.22 if weird_count == 0 else 0.38
    if (alnum_count / total_non_space) < min_alnum_ratio:
        return ""

    return cleaned


class BaseOCR(ABC):
    """Common interface for all OCR engines."""

    name: str = "base"
    last_raw_text: str = ""
    last_clean_text: str = ""
    was_last_garbage: bool = False

    async def extract_text(self, image: np.ndarray) -> str:
        """Recognize text in a preprocessed grayscale image and return sanitized, noise-filtered text."""
        if image is None or image.size == 0:
            self.last_raw_text = ""
            self.last_clean_text = ""
            self.was_last_garbage = False
            return ""
        raw = await self._recognize(image)
        if not raw or not raw.strip():
            self.last_raw_text = ""
            self.last_clean_text = ""
            self.was_last_garbage = False
            return ""
        raw_single_line = " ".join(raw.split())
        sanitized = sanitize_text(raw)
        filtered = filter_ocr_garbage(sanitized)
        self.last_raw_text = raw_single_line
        self.last_clean_text = filtered
        self.was_last_garbage = not bool(filtered)
        if not filtered:
            logger.debug("Filtered OCR garbage (%s): raw=%r sanitized=%r", self.name, raw, sanitized)
        return filtered

    @abstractmethod
    async def _recognize(self, image: np.ndarray) -> str:
        """Return raw recognized text; lines separated by '\\n'."""

    def close(self) -> None:
        """Release engine resources (optional)."""
