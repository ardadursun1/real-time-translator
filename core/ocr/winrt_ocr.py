from __future__ import annotations

import logging

import cv2
import numpy as np

from core.ocr.base import BaseOCR

logger = logging.getLogger(__name__)


class OcrUnavailableError(RuntimeError):
    pass


def _import_winrt():
    try:
        from winrt.windows.globalization import Language
        from winrt.windows.graphics.imaging import BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap
        from winrt.windows.media.ocr import OcrEngine
        from winrt.windows.storage.streams import DataWriter
    except ImportError as exc:
        raise OcrUnavailableError(
            "Windows OCR bindings are missing. Install requirements.txt (winrt-* packages)."
        ) from exc
    return Language, BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap, OcrEngine, DataWriter


def available_languages() -> list[str]:
    """Language tags for which a Windows OCR pack is installed."""
    *_, OcrEngine, _ = _import_winrt()
    return [lang.language_tag for lang in OcrEngine.available_recognizer_languages]


class WinRtOcr(BaseOCR):
    """Windows.Media.Ocr engine (built into Windows 10/11, no extra install besides language packs)."""

    name = "winrt"

    def __init__(self, language_tag: str | None = None) -> None:
        (Language, self._alpha_mode, self._pixel_format, self._software_bitmap,
         OcrEngine, self._data_writer) = _import_winrt()

        if language_tag:
            language = Language(language_tag)
            if not OcrEngine.is_language_supported(language):
                raise OcrUnavailableError(
                    f"OCR language '{language_tag}' is not installed. Installed: "
                    f"{', '.join(available_languages()) or 'none'}. Install it from "
                    "Settings > Time & language > Language, or (admin PowerShell): "
                    f"Add-WindowsCapability -Online -Name 'Language.OCR~~~{language_tag}~0.0.1.0'"
                )
            engine = OcrEngine.try_create_from_language(language)
        else:
            engine = OcrEngine.try_create_from_user_profile_languages()

        if engine is None:
            raise OcrUnavailableError("Windows OCR engine could not be created.")
        self._engine = engine
        self._max_dimension = int(OcrEngine.max_image_dimension)
        logger.info(
            "WinRT OCR ready: language=%s max_dim=%d",
            engine.recognizer_language.language_tag, self._max_dimension,
        )

    def _fit_to_engine_limit(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        longest = max(height, width)
        if longest <= self._max_dimension:
            return image
        factor = self._max_dimension / longest
        return cv2.resize(
            image, (max(1, int(width * factor)), max(1, int(height * factor))),
            interpolation=cv2.INTER_AREA,
        )

    def _to_software_bitmap(self, gray: np.ndarray):
        bgra = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
        height, width = bgra.shape[:2]
        writer = self._data_writer()
        writer.write_bytes(bgra.tobytes())
        return self._software_bitmap.create_copy_from_buffer(
            writer.detach_buffer(), self._pixel_format.BGRA8, width, height,
            self._alpha_mode.PREMULTIPLIED,
        )

    async def _recognize(self, image: np.ndarray) -> str:
        if image.ndim != 2:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        bitmap = self._to_software_bitmap(self._fit_to_engine_limit(image))
        result = await self._engine.recognize_async(bitmap)
        return "\n".join(line.text for line in result.lines)
