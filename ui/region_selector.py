"""F9 Setup Mode positioning UI for OCR reading box and translation display box."""
from __future__ import annotations

import ctypes
import json
import logging
import os
import sys
import tempfile
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from core.capture import CaptureError, Region, monitor_bounds
from core.i18n import get_i18n, t
from ui.overlay import (
    OverlayStyle, apply_overlay_win32_flags, find_qscreen_for_monitor, move_widget_physical,
)

logger = logging.getLogger(__name__)

DEFAULT_SETTINGS_PATH = Path("config/user_settings.json")
_WM_HOTKEY = 0x0312
VK_F9 = 0x78
VK_F10 = 0x79
_VK_F9 = VK_F9
_MOD_NOREPEAT = 0x4000
HOTKEY_ID_F9 = 0xA9F9
HOTKEY_ID_F10 = 0xA9FA
_HOTKEY_ID_F9 = HOTKEY_ID_F9

_MIN_WIDTH = 120
_MIN_HEIGHT = 40
_HANDLE_PX = 10


@dataclass(frozen=True)
class LayoutSettings:
    monitor: int
    ocr_region: Region
    overlay_region: Region
    overlay_style: OverlayStyle = OverlayStyle.BAND


def default_layout_for_monitor(
    monitor_index: int = 0,
    style: OverlayStyle = OverlayStyle.BAND,
) -> LayoutSettings:
    _, _, mon_w, mon_h = monitor_bounds(monitor_index)
    box_w = max(_MIN_WIDTH, min(1000, int(mon_w * 0.56)))
    box_h = max(_MIN_HEIGHT, min(130, int(mon_h * 0.11)))
    left = (mon_w - box_w) // 2
    ocr_top = max(0, mon_h - box_h - int(mon_h * 0.08))
    overlay_top = max(0, ocr_top - box_h - 16)
    return LayoutSettings(
        monitor=monitor_index,
        ocr_region=Region(left, ocr_top, box_w, box_h),
        overlay_region=Region(left, overlay_top, box_w, box_h),
        overlay_style=style,
    )


def _region_from_dict(data: object, mon_w: int, mon_h: int) -> Region | None:
    if not isinstance(data, dict):
        return None
    try:
        left = int(data["left"])
        top = int(data["top"])
        width = int(data["width"])
        height = int(data["height"])
    except (KeyError, TypeError, ValueError):
        return None
    width = max(_MIN_WIDTH, min(width, mon_w))
    height = max(_MIN_HEIGHT, min(height, mon_h))
    left = max(0, min(left, mon_w - width))
    top = max(0, min(top, mon_h - height))
    try:
        return Region(left, top, width, height)
    except ValueError:
        return None


def load_layout_settings(
    path: Path = DEFAULT_SETTINGS_PATH,
    monitor_override: int | None = None,
    roi_override: Region | None = None,
    overlay_roi_override: Region | None = None,
    style_override: OverlayStyle | None = None,
) -> LayoutSettings:
    raw: dict = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = loaded
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read settings from %s: %s", path, exc)

    monitor = monitor_override if monitor_override is not None else int(raw.get("monitor", 0))
    try:
        _, _, mon_w, mon_h = monitor_bounds(monitor)
    except CaptureError:
        monitor = 0
        _, _, mon_w, mon_h = monitor_bounds(0)

    style_val = raw.get("overlay_style", OverlayStyle.BAND.value)
    try:
        style = style_override if style_override is not None else OverlayStyle(style_val)
    except ValueError:
        style = OverlayStyle.BAND

    defaults = default_layout_for_monitor(monitor, style)
    ocr_region = (
        roi_override
        or _region_from_dict(raw.get("ocr_region"), mon_w, mon_h)
        or defaults.ocr_region
    )
    overlay_region = (
        overlay_roi_override
        or _region_from_dict(raw.get("overlay_region"), mon_w, mon_h)
        or defaults.overlay_region
    )
    return LayoutSettings(
        monitor=monitor,
        ocr_region=ocr_region,
        overlay_region=overlay_region,
        overlay_style=style,
    )


def save_layout_settings(settings: LayoutSettings, path: Path = DEFAULT_SETTINGS_PATH) -> None:
    """Atomically persist layout coordinates into config/user_settings.json."""
    existing: dict = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}

    existing.update(
        {
            "monitor": settings.monitor,
            "overlay_style": settings.overlay_style.value,
            "ocr_region": {
                "left": settings.ocr_region.left,
                "top": settings.ocr_region.top,
                "width": settings.ocr_region.width,
                "height": settings.ocr_region.height,
            },
            "overlay_region": {
                "left": settings.overlay_region.left,
                "top": settings.overlay_region.top,
                "width": settings.overlay_region.width,
                "height": settings.overlay_region.height,
            },
        }
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".settings_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            json.dump(existing, tmp_file, indent=2, ensure_ascii=False)
            tmp_file.write("\n")
        os.replace(tmp_name, path)
    except OSError as exc:
        logger.error("Failed to save settings to %s: %s", path, exc)
        try:
            os.unlink(tmp_name)
        except OSError:
            pass


class GlobalHotkeyFilter(QWidget):
    """Hidden Win32 message target that receives global F9 hotkey events without stealing focus.

    Combines Win32 RegisterHotKey(HWND) with a lightweight GetAsyncKeyState fallback so F9
    still works even if another background tool has already claimed the global F9 hotkey.
    """

    def __init__(self, on_trigger, hotkey_id: int = HOTKEY_ID_F9) -> None:
        super().__init__(None)
        self._on_trigger = on_trigger
        self._hotkey_id = int(hotkey_id)
        self._registered = False
        self._hwnd: int | None = None
        self._vk = _VK_F9
        self._was_down = False
        self._last_trigger_ms = 0.0
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(40)
        self._poll_timer.timeout.connect(self._poll_key_state)
        self._user32 = ctypes.WinDLL("user32", use_last_error=True) if sys.platform == "win32" else None
        if self._user32 is not None:
            self._user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
            self._user32.RegisterHotKey.restype = wintypes.BOOL
            self._user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
            self._user32.UnregisterHotKey.restype = wintypes.BOOL
            self._user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
            self._user32.GetAsyncKeyState.restype = ctypes.c_short

    def register(self, vk: int = VK_F9) -> bool:
        if self._user32 is None:
            return False
        self._vk = vk
        self._hwnd = int(self.winId())
        if self._user32.RegisterHotKey(wintypes.HWND(self._hwnd), self._hotkey_id, _MOD_NOREPEAT, vk):
            self._registered = True
        else:
            err = ctypes.get_last_error()
            logger.info("RegisterHotKey(0x%X) unavailable (error %d); using key-state polling.", vk, err)
        self._was_down = bool(self._user32.GetAsyncKeyState(self._vk) & 0x8000)
        self._poll_timer.start()
        return True

    def unregister(self) -> None:
        self._poll_timer.stop()
        if self._user32 is not None and self._registered and self._hwnd is not None:
            self._user32.UnregisterHotKey(wintypes.HWND(self._hwnd), self._hotkey_id)
            self._registered = False
        self.close()

    def _fire_debounced(self) -> None:
        import time

        now = time.monotonic() * 1000.0
        if now - self._last_trigger_ms < 250.0:
            return
        self._last_trigger_ms = now
        self._on_trigger()

    def _poll_key_state(self) -> None:
        if self._user32 is None:
            return
        is_down = bool(self._user32.GetAsyncKeyState(self._vk) & 0x8000)
        if is_down and not self._was_down:
            self._was_down = True
            self._fire_debounced()
        elif not is_down:
            self._was_down = False

    def nativeEvent(self, event_type, message):  # noqa: N802
        addr = int(message)
        if addr:
            msg = wintypes.MSG.from_address(addr)
            if msg.message == _WM_HOTKEY and msg.wParam == self._hotkey_id:
                self._was_down = True
                self._fire_debounced()
                return True, 0
        return super().nativeEvent(event_type, message)


class DraggableBox(QWidget):
    """Frameless resizable/draggable box used in F9 Setup Mode."""

    region_changed = Signal(Region)

    def __init__(
        self,
        title: str,
        subtitle: str,
        border_color: QColor,
        fill_color: QColor,
        region: Region,
        monitor_index: int = 0,
    ) -> None:
        super().__init__(None)
        self._title = title
        self._subtitle = subtitle
        self._border_color = border_color
        self._fill_color = fill_color
        self._region = region
        self._monitor_index = monitor_index
        self._drag_edges = ""
        self._drag_start_cursor = QPoint()
        self._drag_start_region = region

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.set_region(region, monitor_index)

    @property
    def region(self) -> Region:
        return self._region

    def set_labels(self, title: str, subtitle: str) -> None:
        self._title = title
        self._subtitle = subtitle
        self.update()

    def set_region(self, region: Region, monitor_index: int | None = None) -> None:
        if monitor_index is not None:
            self._monitor_index = monitor_index
        self._region = region
        move_widget_physical(self, region, self._monitor_index)
        self._apply_win32_flags()
        self.update()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._apply_win32_flags()

    def _apply_win32_flags(self) -> None:
        if self.winId():
            apply_overlay_win32_flags(
                int(self.winId()),
                click_through=False,
                no_activate=True,
                exclude_from_capture=True,
            )

    def _physical_cursor(self) -> QPoint:
        if sys.platform == "win32":
            pt = wintypes.POINT()
            ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
            return QPoint(pt.x, pt.y)
        scr = find_qscreen_for_monitor(self._monitor_index)
        ratio = scr.devicePixelRatio() if scr is not None else 1.0
        pos = QCursor.pos()
        return QPoint(round(pos.x() * ratio), round(pos.y() * ratio))

    def _hit_test(self, pos: QPoint) -> str:
        rect = self.rect()
        edges = ""
        if pos.y() <= _HANDLE_PX:
            edges += "T"
        elif pos.y() >= rect.height() - _HANDLE_PX:
            edges += "B"
        if pos.x() <= _HANDLE_PX:
            edges += "L"
        elif pos.x() >= rect.width() - _HANDLE_PX:
            edges += "R"
        return edges or "MOVE"

    def _update_cursor_shape(self, edges: str) -> None:
        mapping = {
            "TL": Qt.CursorShape.SizeFDiagCursor,
            "BR": Qt.CursorShape.SizeFDiagCursor,
            "TR": Qt.CursorShape.SizeBDiagCursor,
            "BL": Qt.CursorShape.SizeBDiagCursor,
            "L": Qt.CursorShape.SizeHorCursor,
            "R": Qt.CursorShape.SizeHorCursor,
            "T": Qt.CursorShape.SizeVerCursor,
            "B": Qt.CursorShape.SizeVerCursor,
            "MOVE": Qt.CursorShape.SizeAllCursor,
        }
        self.setCursor(mapping.get(edges, Qt.CursorShape.ArrowCursor))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_edges = self._hit_test(event.position().toPoint())
            self._drag_start_cursor = self._physical_cursor()
            self._drag_start_region = self._region
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if not self._drag_edges:
            self._update_cursor_shape(self._hit_test(event.position().toPoint()))
            return

        cur = self._physical_cursor()
        dx = cur.x() - self._drag_start_cursor.x()
        dy = cur.y() - self._drag_start_cursor.y()
        _, _, mon_w, mon_h = monitor_bounds(self._monitor_index)
        start = self._drag_start_region

        if self._drag_edges == "MOVE":
            new_l = max(0, min(start.left + dx, mon_w - start.width))
            new_t = max(0, min(start.top + dy, mon_h - start.height))
            new_region = Region(new_l, new_t, start.width, start.height)
        else:
            left, top, right, bottom = start.as_ltrb
            if "L" in self._drag_edges:
                left = max(0, min(left + dx, right - _MIN_WIDTH))
            if "R" in self._drag_edges:
                right = min(mon_w, max(right + dx, left + _MIN_WIDTH))
            if "T" in self._drag_edges:
                top = max(0, min(top + dy, bottom - _MIN_HEIGHT))
            if "B" in self._drag_edges:
                bottom = min(mon_h, max(bottom + dy, top + _MIN_HEIGHT))
            new_region = Region(left, top, right - left, bottom - top)

        if new_region != self._region:
            self.set_region(new_region)
            self.region_changed.emit(new_region)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._drag_edges:
            self._drag_edges = ""
            self.region_changed.emit(self._region)
            event.accept()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing
        )
        rect = self.rect().adjusted(2, 2, -2, -2)
        painter.setBrush(self._fill_color)
        pen = QPen(self._border_color, 2.5, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawRoundedRect(rect, 6.0, 6.0)

        # Corner resize handles
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._border_color)
        hs = 8
        for hx, hy in (
            (rect.left(), rect.top()),
            (rect.right() - hs, rect.top()),
            (rect.left(), rect.bottom() - hs),
            (rect.right() - hs, rect.bottom() - hs),
        ):
            painter.drawRect(QRect(hx, hy, hs, hs))

        # Header badge + coordinates
        header_font = QFont("Segoe UI", 10, QFont.Weight.Bold)
        painter.setFont(header_font)
        coords = f"{self._region.left},{self._region.top} ({self._region.width}x{self._region.height})"
        badge_text = f" {self._title}  [{coords}] — {self._subtitle} "
        fm = painter.fontMetrics()
        bw = min(rect.width() - 8, fm.horizontalAdvance(badge_text) + 12)
        bh = fm.height() + 6
        badge_rect = QRect(rect.left() + 6, rect.top() + 6, bw, bh)
        painter.setBrush(QColor(10, 10, 14, 220))
        painter.drawRoundedRect(badge_rect, 4.0, 4.0)
        painter.setPen(self._border_color)
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, badge_text)


class RegionSelectorController:
    """Manages F9 toggling between Setup Mode (draggable boxes) and Game Mode (locked click-through)."""

    def __init__(
        self,
        settings: LayoutSettings,
        on_commit,
        settings_path: Path = DEFAULT_SETTINGS_PATH,
    ) -> None:
        self._settings = settings
        self._on_commit = on_commit
        self._settings_path = settings_path
        self._setup_active = False

        self.ocr_box = DraggableBox(
            title=t("selector.ocr_title"),
            subtitle=t("selector.ocr_subtitle"),
            border_color=QColor(0, 210, 255),
            fill_color=QColor(0, 180, 255, 45),
            region=settings.ocr_region,
            monitor_index=settings.monitor,
        )
        self.overlay_box = DraggableBox(
            title=t("selector.overlay_title"),
            subtitle=t("selector.overlay_subtitle"),
            border_color=QColor(70, 240, 130),
            fill_color=QColor(40, 200, 100, 45),
            region=settings.overlay_region,
            monitor_index=settings.monitor,
        )
        get_i18n().subscribe(self._on_language_changed)

    def _on_language_changed(self, _lang: str) -> None:
        self.retranslate_ui()

    def retranslate_ui(self) -> None:
        self.ocr_box.set_labels(t("selector.ocr_title"), t("selector.ocr_subtitle"))
        self.overlay_box.set_labels(t("selector.overlay_title"), t("selector.overlay_subtitle"))

    @property
    def is_setup_mode(self) -> bool:
        return self._setup_active

    @property
    def settings(self) -> LayoutSettings:
        return self._settings

    def set_overlay_style(self, style: OverlayStyle) -> None:
        self._settings = LayoutSettings(
            monitor=self._settings.monitor,
            ocr_region=self._settings.ocr_region,
            overlay_region=self._settings.overlay_region,
            overlay_style=style,
        )

    def toggle_mode(self) -> bool:
        """Toggle between Setup Mode and Game Mode. Returns True if now in Setup Mode."""
        if self._setup_active:
            self.enter_game_mode()
        else:
            self.enter_setup_mode()
        return self._setup_active

    def enter_setup_mode(self) -> None:
        if self._setup_active:
            return
        self._setup_active = True
        self.ocr_box.set_region(self._settings.ocr_region, self._settings.monitor)
        self.overlay_box.set_region(self._settings.overlay_region, self._settings.monitor)
        self.ocr_box.show()
        self.overlay_box.show()
        logger.info("Entered SETUP MODE (F9). Drag/resize boxes, press F9 again to lock.")

    def enter_game_mode(self) -> None:
        if not self._setup_active:
            return
        self._setup_active = False
        self.ocr_box.hide()
        self.overlay_box.hide()
        self._settings = LayoutSettings(
            monitor=self._settings.monitor,
            ocr_region=self.ocr_box.region,
            overlay_region=self.overlay_box.region,
            overlay_style=self._settings.overlay_style,
        )
        save_layout_settings(self._settings, self._settings_path)
        logger.info(
            "Entered GAME MODE (F9). Saved OCR=%s Overlay=%s",
            self._settings.ocr_region, self._settings.overlay_region,
        )
        self._on_commit(self._settings)

    def close(self) -> None:
        get_i18n().unsubscribe(self._on_language_changed)
        self.ocr_box.close()
        self.overlay_box.close()
