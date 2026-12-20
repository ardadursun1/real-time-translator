"""Live TopMost OCR Debug Preview window excluded from screen capture (WDA_EXCLUDEFROMCAPTURE)."""
from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCloseEvent, QFont, QImage, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from core.i18n import get_i18n, t
from ui.overlay import apply_overlay_win32_flags

PREVIEW_MIN_INTERVAL_MS = 180  # ~5.5 FPS max image conversion rate


def _truncate_one_line(value: str, limit: int = 44) -> str:
    compact = " ".join((value or "").split())
    if not compact:
        return "—"
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1] + "…"


class OcrDebugPreviewWindow(QWidget):
    """Floating diagnostic window displaying preprocessed OCR frames and debouncer state."""

    user_closed = Signal()

    def __init__(
        self,
        min_interval_ms: int = PREVIEW_MIN_INTERVAL_MS,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._min_interval_ms = max(50, int(min_interval_ms))
        self._last_image_ms = 0.0
        self._suppress_close_signal = False
        self._has_image = False
        self._last_raw = ""
        self._last_clean = ""
        self._last_state = "IDLE"

        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setMinimumSize(460, 175)
        self.resize(560, 210)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setFrameShape(QFrame.Shape.StyledPanel)
        self._image_label.setStyleSheet(
            "QLabel { background-color: #14161a; color: #9aa4b2; border: 1px solid #2e3440; border-radius: 4px; }"
        )
        self._image_label.setMinimumHeight(115)
        root.addWidget(self._image_label, 1)

        self._status_label = QLabel()
        self._status_label.setFont(QFont("Consolas", 9))
        self._status_label.setStyleSheet(
            "QLabel { background-color: #1d2026; color: #e5e9f0; padding: 4px 8px; border-radius: 4px; }"
        )
        root.addWidget(self._status_label)

        self.retranslate_ui()
        get_i18n().subscribe(self._on_language_changed)

    def _on_language_changed(self, _lang: str) -> None:
        self.retranslate_ui()

    def retranslate_ui(self) -> None:
        self.setWindowTitle(t("preview.window_title"))
        if not self._has_image:
            self._image_label.setText(t("preview.waiting"))
        self._refresh_status_text()

    def _refresh_status_text(self) -> None:
        self._status_label.setText(
            t(
                "preview.status_line",
                raw=_truncate_one_line(self._last_raw),
                clean=_truncate_one_line(self._last_clean),
                state=self._last_state or "IDLE",
            )
        )

    def _enforce_capture_exclusion(self) -> None:
        hwnd = int(self.winId())
        if hwnd:
            apply_overlay_win32_flags(
                hwnd,
                click_through=False,
                no_activate=False,
                exclude_from_capture=True,
                show_window=self.isVisible(),
            )

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._enforce_capture_exclusion()

    def set_preview_enabled(self, enabled: bool) -> None:
        """Show or hide the preview window programmatically without firing user_closed."""
        if enabled:
            if not self.isVisible():
                self.show()
                self._enforce_capture_exclusion()
        else:
            self._suppress_close_signal = True
            try:
                self.hide()
            finally:
                self._suppress_close_signal = False

    def update_state_only(self, debouncer_state: str) -> None:
        if not self.isVisible():
            return
        if debouncer_state != self._last_state:
            self._last_state = debouncer_state
            self._refresh_status_text()

    def update_preview(
        self,
        image: np.ndarray | None,
        ocr_raw: str,
        ocr_clean: str,
        debouncer_state: str,
    ) -> bool:
        """Render throttled (~5-6 FPS) preprocessed OCR image and live status line.

        Returns True if the image pixmap was refreshed on this call, False if throttled/hidden.
        """
        if not self.isVisible():
            return False

        self._last_raw = ocr_raw
        self._last_clean = ocr_clean
        self._last_state = debouncer_state
        self._refresh_status_text()

        if image is None or image.size == 0:
            return False

        now_ms = time.monotonic() * 1000.0
        if self._has_image and (now_ms - self._last_image_ms) < self._min_interval_ms:
            return False

        qimg = self._numpy_to_qimage(image)
        if qimg is None:
            return False

        self._last_image_ms = now_ms
        self._has_image = True
        avail_w = max(200, self._image_label.width() - 8)
        avail_h = max(80, self._image_label.height() - 8)
        pixmap = QPixmap.fromImage(qimg).scaled(
            avail_w,
            avail_h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._image_label.setPixmap(pixmap)
        return True

    @staticmethod
    def _numpy_to_qimage(image: np.ndarray) -> QImage | None:
        arr = np.ascontiguousarray(image)
        if arr.ndim == 2:
            h, w = arr.shape
            return QImage(arr.data, w, h, int(arr.strides[0]), QImage.Format.Format_Grayscale8).copy()
        if arr.ndim == 3 and arr.shape[2] == 3:
            h, w, _ = arr.shape
            return QImage(arr.data, w, h, int(arr.strides[0]), QImage.Format.Format_BGR888).copy()
        return None

    def force_close(self) -> None:
        get_i18n().unsubscribe(self._on_language_changed)
        self._suppress_close_signal = True
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if not self._suppress_close_signal:
            event.ignore()
            self.hide()
            self.user_closed.emit()
            return
        super().closeEvent(event)
