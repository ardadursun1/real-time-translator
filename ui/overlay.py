"""Click-through transparent subtitle overlay window (PySide6 + Win32 flags)."""
from __future__ import annotations

import ctypes
import logging
import sys
import time
from ctypes import wintypes
from enum import Enum

from PySide6.QtCore import QPoint, QRect, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QScreen
from PySide6.QtWidgets import QApplication, QWidget

from core.capture import Region, monitor_bounds

logger = logging.getLogger(__name__)

_GWL_EXSTYLE = -20
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_NOACTIVATE = 0x08000000
_WS_EX_TOOLWINDOW = 0x00000080

_HWND_TOPMOST = -1
_SWP_NOMOVE = 0x0002
_SWP_NOSIZE = 0x0001
_SWP_NOACTIVATE = 0x0010
_SWP_FRAMECHANGED = 0x0020
_SWP_SHOWWINDOW = 0x0040

_WDA_NONE = 0x00000000
_WDA_EXCLUDEFROMCAPTURE = 0x00000011

DEFAULT_STREAM_THROTTLE_MS = 50


class OverlayStyle(str, Enum):
    BAND = "band"
    OUTLINE = "outline"


def _win32_user32() -> ctypes.WinDLL | None:
    if sys.platform != "win32":
        return None
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    is_64 = ctypes.sizeof(ctypes.c_void_p) == 8
    long_ptr = ctypes.c_longlong if is_64 else ctypes.c_long
    get_long = user32.GetWindowLongPtrW if is_64 else user32.GetWindowLongW
    set_long = user32.SetWindowLongPtrW if is_64 else user32.SetWindowLongW
    get_long.argtypes = [wintypes.HWND, ctypes.c_int]
    get_long.restype = long_ptr
    set_long.argtypes = [wintypes.HWND, ctypes.c_int, long_ptr]
    set_long.restype = long_ptr
    user32._get_long_ptr = get_long
    user32._set_long_ptr = set_long
    user32.SetWindowPos.argtypes = [
        wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT,
    ]
    user32.SetWindowPos.restype = wintypes.BOOL
    user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    user32.MoveWindow.argtypes = [
        wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.BOOL,
    ]
    user32.MoveWindow.restype = wintypes.BOOL
    return user32


_USER32 = _win32_user32()


def apply_overlay_win32_flags(
    hwnd: int,
    *,
    click_through: bool = True,
    no_activate: bool = True,
    exclude_from_capture: bool = True,
    show_window: bool = True,
) -> None:
    """Apply TopMost, WS_EX_TRANSPARENT, WS_EX_NOACTIVATE and WDA_EXCLUDEFROMCAPTURE to a window."""
    if _USER32 is None or not hwnd:
        return
    style = _USER32._get_long_ptr(hwnd, _GWL_EXSTYLE)
    style |= _WS_EX_LAYERED | _WS_EX_TOOLWINDOW
    if no_activate:
        style |= _WS_EX_NOACTIVATE
    else:
        style &= ~_WS_EX_NOACTIVATE
    if click_through:
        style |= _WS_EX_TRANSPARENT
    else:
        style &= ~_WS_EX_TRANSPARENT
    _USER32._set_long_ptr(hwnd, _GWL_EXSTYLE, style)
    swp_flags = _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE | _SWP_FRAMECHANGED
    if show_window:
        swp_flags |= _SWP_SHOWWINDOW
    _USER32.SetWindowPos(
        hwnd,
        wintypes.HWND(_HWND_TOPMOST),
        0, 0, 0, 0,
        swp_flags,
    )
    affinity = _WDA_EXCLUDEFROMCAPTURE if exclude_from_capture else _WDA_NONE
    if not _USER32.SetWindowDisplayAffinity(hwnd, affinity):
        err = ctypes.get_last_error()
        logger.warning("SetWindowDisplayAffinity(0x%X) failed with error %d", affinity, err)


def find_qscreen_for_monitor(monitor_index: int) -> QScreen:
    """Match the physical monitor index to the corresponding QScreen."""
    screens = QApplication.screens()
    if not screens:
        return QApplication.primaryScreen()
    try:
        mon_left, mon_top, mon_w, mon_h = monitor_bounds(monitor_index)
    except Exception:
        return QApplication.primaryScreen()
    center = QPoint(mon_left + mon_w // 2, mon_top + mon_h // 2)
    for scr in screens:
        ratio = scr.devicePixelRatio()
        geo = scr.geometry()
        phys_rect = QRect(
            round(geo.x() * ratio),
            round(geo.y() * ratio),
            round(geo.width() * ratio),
            round(geo.height() * ratio),
        )
        if phys_rect.contains(center):
            return scr
    return screens[min(monitor_index, len(screens) - 1)]


def move_widget_physical(widget: QWidget, region: Region, monitor_index: int = 0) -> None:
    """Position a top-level widget using physical pixel coordinates relative to monitor_index."""
    mon_left, mon_top, _, _ = monitor_bounds(monitor_index)
    phys_x = mon_left + region.left
    phys_y = mon_top + region.top
    scr = find_qscreen_for_monitor(monitor_index)
    ratio = scr.devicePixelRatio() if scr is not None else 1.0
    if scr is not None:
        sgeo = scr.geometry()
        dip_x = sgeo.x() + round(region.left / ratio)
        dip_y = sgeo.y() + round(region.top / ratio)
    else:
        dip_x = round(phys_x / ratio)
        dip_y = round(phys_y / ratio)
    dip_w = max(8, round(region.width / ratio))
    dip_h = max(8, round(region.height / ratio))
    widget.setGeometry(dip_x, dip_y, dip_w, dip_h)
    if _USER32 is not None and widget.winId():
        _USER32.MoveWindow(int(widget.winId()), phys_x, phys_y, region.width, region.height, True)


class SubtitleOverlay(QWidget):
    """Click-through, non-activating subtitle display window excluded from screen capture."""

    _stream_text_signal = Signal(str)
    _final_text_signal = Signal(str)
    _clear_text_signal = Signal()

    def __init__(
        self,
        region: Region,
        monitor_index: int = 0,
        style: OverlayStyle = OverlayStyle.BAND,
        font_family: str = "Segoe UI",
        font_size: int = 20,
        visible: bool = True,
        stream_throttle_ms: int = DEFAULT_STREAM_THROTTLE_MS,
    ) -> None:
        super().__init__(None)
        self._region = region
        self._monitor_index = monitor_index
        self._style = style
        self._text = ""
        self._throttle_ms = max(0, int(stream_throttle_ms))
        self._pending_stream_text: str | None = None
        self._last_render_ms: float = 0.0
        self._throttle_timer = QTimer(self)
        self._throttle_timer.setSingleShot(True)
        self._throttle_timer.timeout.connect(self._flush_throttled_stream)

        self._badge_text = ""
        self._badge_timer = QTimer(self)
        self._badge_timer.setSingleShot(True)
        self._badge_timer.timeout.connect(self._clear_badge)

        self._stream_text_signal.connect(self._on_stream_text)
        self._final_text_signal.connect(self._on_final_text)
        self._clear_text_signal.connect(self._on_clear_text)

        self._font = QFont(font_family, font_size, QFont.Weight.Bold)
        self._bg_color = QColor(12, 12, 16, 195)
        self._text_color = QColor(255, 255, 255)
        self._outline_color = QColor(0, 0, 0, 245)

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        if visible:
            self.show()
        self.set_region(region, monitor_index)
        self._enforce_native_flags()

    @property
    def region(self) -> Region:
        return self._region

    @property
    def style_mode(self) -> OverlayStyle:
        return self._style

    def set_style_mode(self, style: OverlayStyle) -> None:
        if self._style is not style:
            self._style = style
            self.update()

    def set_font_size(self, font_size: int) -> None:
        clamped = max(10, min(64, int(font_size)))
        if self._font.pointSize() != clamped:
            self._font.setPointSize(clamped)
            self.update()

    def set_region(self, region: Region, monitor_index: int | None = None) -> None:
        self._region = region
        if monitor_index is not None:
            self._monitor_index = monitor_index
        move_widget_physical(self, self._region, self._monitor_index)
        self._enforce_native_flags()
        self.update()

    @property
    def current_text(self) -> str:
        return self._text

    def set_streaming_text(self, text: str) -> None:
        """Thread-safe throttled (~50 ms) update for live token streaming."""
        if QThread.currentThread() is self.thread():
            self._on_stream_text(text)
        else:
            self._stream_text_signal.emit(text)

    def set_text(self, text: str) -> None:
        """Thread-safe immediate update for final translations; cancels any pending stream chunk."""
        if QThread.currentThread() is self.thread():
            self._on_final_text(text)
        else:
            self._final_text_signal.emit(text)

    def clear_text(self) -> None:
        """Thread-safe immediate clear; cancels any pending throttled stream chunk."""
        if QThread.currentThread() is self.thread():
            self._on_clear_text()
        else:
            self._clear_text_signal.emit()

    def _apply_rendered_text(self, cleaned: str, now_ms: float) -> None:
        self._last_render_ms = now_ms
        if cleaned == self._text:
            return
        self._text = cleaned
        if not self.isVisible():
            self.show()
            self._enforce_native_flags()
        self.update()

    def _flush_throttled_stream(self) -> None:
        pending = self._pending_stream_text
        self._pending_stream_text = None
        if pending:
            self._apply_rendered_text(pending, time.monotonic() * 1000.0)

    def _on_stream_text(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned or cleaned == self._text:
            return
        now_ms = time.monotonic() * 1000.0
        elapsed_ms = now_ms - self._last_render_ms
        if not self._throttle_timer.isActive() and elapsed_ms >= self._throttle_ms:
            self._pending_stream_text = None
            self._apply_rendered_text(cleaned, now_ms)
        else:
            self._pending_stream_text = cleaned
            if not self._throttle_timer.isActive():
                wait_ms = max(1, int(round(self._throttle_ms - elapsed_ms)))
                self._throttle_timer.start(wait_ms)

    def _on_final_text(self, text: str) -> None:
        self._throttle_timer.stop()
        self._pending_stream_text = None
        cleaned = text.strip()
        if not cleaned:
            return
        self._apply_rendered_text(cleaned, time.monotonic() * 1000.0)

    def _on_clear_text(self) -> None:
        self._throttle_timer.stop()
        self._pending_stream_text = None
        if self._text:
            self._text = ""
            self.update()

    def flash_badge(self, label: str, duration_ms: int = 1200) -> None:
        """Briefly display a tiny non-intrusive corner badge (e.g. F10 bookmark confirmation)."""
        self._badge_text = label.strip()
        if not self._badge_text:
            return
        if not self.isVisible():
            self.show()
            self._enforce_native_flags()
        self._badge_timer.start(max(200, int(duration_ms)))
        self.update()

    def _clear_badge(self) -> None:
        if self._badge_text:
            self._badge_text = ""
            self.update()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._throttle_timer.stop()
        self._badge_timer.stop()
        self._pending_stream_text = None
        super().closeEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._enforce_native_flags()

    def _enforce_native_flags(self) -> None:
        hwnd = int(self.winId())
        apply_overlay_win32_flags(
            hwnd,
            click_through=True,
            no_activate=True,
            exclude_from_capture=True,
            show_window=self.isVisible(),
        )

    def _wrap_lines(self, metrics: QFontMetrics, max_width: int) -> list[str]:
        lines: list[str] = []
        for paragraph in self._text.splitlines():
            words = paragraph.split()
            if not words:
                continue
            current = words[0]
            for word in words[1:]:
                candidate = f"{current} {word}"
                if metrics.horizontalAdvance(candidate) <= max_width:
                    current = candidate
                else:
                    lines.append(current)
                    current = word
            lines.append(current)
        return lines

    def paintEvent(self, _event) -> None:  # noqa: N802
        if not self._text and not self._badge_text:
            return

        painter = QPainter(self)
        painter.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing
        )
        rect = self.rect()

        if self._badge_text:
            badge_font = QFont("Segoe UI", 9, QFont.Weight.Bold)
            painter.setFont(badge_font)
            bfm = painter.fontMetrics()
            bw = bfm.horizontalAdvance(self._badge_text) + 16
            bh = bfm.height() + 8
            brect = QRect(max(4, rect.right() - bw - 6), rect.top() + 4, bw, bh)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(210, 125, 18, 225))
            painter.drawRoundedRect(brect, 6.0, 6.0)
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(brect, Qt.AlignmentFlag.AlignCenter, self._badge_text)

        if not self._text:
            return
        pad_x, pad_y = 18, 10
        avail_w = max(40, rect.width() - pad_x * 2)

        font = QFont(self._font)
        metrics = QFontMetrics(font)
        lines = self._wrap_lines(metrics, avail_w)
        # Shrink font gracefully if multiline subtitle exceeds vertical box
        while len(lines) * metrics.lineSpacing() > rect.height() - pad_y * 2 and font.pointSize() > 11:
            font.setPointSize(font.pointSize() - 1)
            metrics = QFontMetrics(font)
            lines = self._wrap_lines(metrics, avail_w)

        painter.setFont(font)
        line_h = metrics.lineSpacing()
        total_h = len(lines) * line_h
        max_line_w = max((metrics.horizontalAdvance(line) for line in lines), default=0)

        if self._style is OverlayStyle.BAND:
            band_w = min(rect.width(), max_line_w + pad_x * 2)
            band_h = min(rect.height(), total_h + pad_y * 2)
            band_x = rect.x() + (rect.width() - band_w) // 2
            band_y = rect.y() + (rect.height() - band_h) // 2
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._bg_color)
            painter.drawRoundedRect(QRect(band_x, band_y, band_w, band_h), 10.0, 10.0)

        start_y = rect.y() + (rect.height() - total_h) // 2 + metrics.ascent()
        for idx, line in enumerate(lines):
            line_w = metrics.horizontalAdvance(line)
            x = float(rect.x() + (rect.width() - line_w) // 2)
            y = float(start_y + idx * line_h)

            if self._style is OverlayStyle.OUTLINE:
                path = QPainterPath()
                path.addText(x, y, font, line)
                pen = QPen(self._outline_color, 4.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(path)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(self._text_color)
                painter.drawPath(path)
            else:
                painter.setPen(self._text_color)
                painter.drawText(round(x), round(y), line)
