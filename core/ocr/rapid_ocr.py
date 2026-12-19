"""Optional RapidOCR (ONNX Runtime) engine for stylized RPG/fantasy fonts (lazy-loaded)."""
from __future__ import annotations

import asyncio
import importlib.util
import logging

import numpy as np

from core.ocr.base import BaseOCR, filter_ocr_garbage, sanitize_text
from core.ocr.winrt_ocr import OcrUnavailableError

logger = logging.getLogger(__name__)

DEFAULT_MIN_CONFIDENCE = 0.55
SHORT_FRAGMENT_MIN_CONFIDENCE = 0.70


def is_rapidocr_available() -> bool:
    """Return True if rapidocr_onnxruntime is installed in the current environment."""
    return importlib.util.find_spec("rapidocr_onnxruntime") is not None


class RapidOcrEngine(BaseOCR):
    """ONNX-based RapidOCR engine. Lazy-loads rapidocr_onnxruntime so WinRT works without it."""

    name = "rapidocr"

    def __init__(
        self,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        short_fragment_min_confidence: float = SHORT_FRAGMENT_MIN_CONFIDENCE,
    ) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
        except ImportError as exc:
            raise OcrUnavailableError(
                "RapidOCR is not installed. Run: pip install rapidocr-onnxruntime"
            ) from exc

        self._min_confidence = min_confidence
        self._short_min_confidence = max(min_confidence, short_fragment_min_confidence)
        try:
            self._engine = RapidOCR()
        except Exception as exc:
            raise OcrUnavailableError(f"RapidOCR initialization failed: {exc}") from exc
        logger.info(
            "RapidOCR (ONNX) ready: min_confidence=%.2f short_min_confidence=%.2f",
            self._min_confidence,
            self._short_min_confidence,
        )

    def _filter_box_text(self, raw_text: str, conf: float) -> str:
        if conf < self._min_confidence or not isinstance(raw_text, str) or not raw_text.strip():
            logger.debug("RapidOCR dropped low-confidence fragment (%.2f): %r", conf, raw_text)
            return ""

        cleaned = filter_ocr_garbage(sanitize_text(raw_text))
        if not cleaned:
            logger.debug("RapidOCR dropped garbage box (%.2f): %r", conf, raw_text)
            return ""

        alnum_len = sum(1 for ch in cleaned if ch.isalpha() or ch.isdecimal())
        is_bracketed_key = cleaned.startswith(("[", "(", "<")) and len(cleaned) <= 6
        if alnum_len <= 2 and not is_bracketed_key and conf < self._short_min_confidence:
            logger.debug(
                "RapidOCR dropped weak short fragment (%.2f < %.2f): %r",
                conf,
                self._short_min_confidence,
                raw_text,
            )
            return ""
        return cleaned

    def _recognize_sync(self, image: np.ndarray) -> str:
        result, _ = self._engine(image)
        if not result:
            return ""
        lines: list[tuple[float, str]] = []
        for entry in result:
            if not entry or len(entry) < 3:
                continue
            box, text, score = entry[0], entry[1], entry[2]
            try:
                conf = float(score)
            except (TypeError, ValueError):
                conf = 1.0
            cleaned = self._filter_box_text(text, conf)
            if not cleaned:
                continue
            # Sort primarily by top-left Y coordinate to preserve multi-line reading order
            top_y = float(box[0][1]) if isinstance(box, (list, tuple)) and box else 0.0
            lines.append((top_y, cleaned))
        lines.sort(key=lambda item: item[0])
        return "\n".join(line_text for _, line_text in lines)

    async def _recognize(self, image: np.ndarray) -> str:
        return await asyncio.to_thread(self._recognize_sync, image)

    def close(self) -> None:
        self._engine = None


RapidOcr = RapidOcrEngine
