from __future__ import annotations

import logging

from core.ocr.base import BaseOCR, filter_ocr_garbage, sanitize_text
from core.ocr.rapid_ocr import RapidOcrEngine, is_rapidocr_available
from core.ocr.winrt_ocr import OcrUnavailableError, WinRtOcr, available_languages

logger = logging.getLogger(__name__)


def create_ocr_engine(engine_name: str = "winrt", language_tag: str | None = None) -> BaseOCR:
    """Instantiate the requested OCR engine ('winrt' or 'rapidocr')."""
    normalized = (engine_name or "winrt").strip().lower()
    if normalized in ("rapid", "rapidocr", "rapid_ocr"):
        return RapidOcrEngine()
    return WinRtOcr(language_tag)


__all__ = [
    "BaseOCR",
    "OcrUnavailableError",
    "RapidOcrEngine",
    "WinRtOcr",
    "available_languages",
    "create_ocr_engine",
    "filter_ocr_garbage",
    "is_rapidocr_available",
    "sanitize_text",
]
