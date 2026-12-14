from __future__ import annotations

import ctypes
import logging
from ctypes import wintypes
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

logger = logging.getLogger(__name__)

PIXEL_DIFF_THRESHOLD = 25
MIN_CHANGED_RATIO = 0.0005
MIN_CHANGED_PIXELS = 12


class CaptureError(RuntimeError):
    pass


class CaptureBackend(str, Enum):
    AUTO = "auto"
    DXGI = "dxgi"
    GDI = "gdi"


@dataclass(frozen=True)
class Region:
    """Capture rectangle in physical pixels, relative to the monitor's top-left corner."""

    left: int
    top: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.left < 0 or self.top < 0:
            raise ValueError("Region origin must be non-negative.")
        if self.width < 8 or self.height < 8:
            raise ValueError("Region must be at least 8x8 pixels.")

    @property
    def as_ltrb(self) -> tuple[int, int, int, int]:
        return self.left, self.top, self.left + self.width, self.top + self.height

    def fits(self, width: int, height: int) -> bool:
        return self.left + self.width <= width and self.top + self.height <= height


class FrameChangeDetector:
    """Decides whether a frame differs enough from the previous one to be worth OCR."""

    def __init__(
        self,
        pixel_threshold: int = PIXEL_DIFF_THRESHOLD,
        min_changed_ratio: float = MIN_CHANGED_RATIO,
        min_changed_pixels: int = MIN_CHANGED_PIXELS,
    ) -> None:
        self._pixel_threshold = pixel_threshold
        self._min_changed_ratio = min_changed_ratio
        self._min_changed_pixels = min_changed_pixels
        self._previous: np.ndarray | None = None

    def reset(self) -> None:
        self._previous = None

    def has_changed(self, frame_bgr: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        previous, self._previous = self._previous, gray
        if previous is None or previous.shape != gray.shape:
            return True
        diff = cv2.absdiff(gray, previous)
        changed = int(np.count_nonzero(diff > self._pixel_threshold))
        required = max(self._min_changed_pixels, int(gray.size * self._min_changed_ratio))
        return changed >= required


# --------------------------------------------------------------------------- DXGI (dxcam)

def _dxgi_duplication_supported(monitor_index: int) -> bool:
    """Probe Desktop Duplication without dxcam's camera constructor.

    dxcam 0.3.0 crashes the whole process (access violation in its cleanup path) when
    DuplicateOutput fails, e.g. on hybrid-GPU laptops. Creating only the duplicator raises
    a normal COMError instead, so it is used as a safe pre-check.
    """
    try:
        import dxcam
        from dxcam.core.backend import create_backend_duplicator

        factory = getattr(dxcam, "__factory")
        duplicator = create_backend_duplicator(
            "dxgi", output=factory.outputs[0][monitor_index], device=factory.devices[0]
        )
        duplicator.release()
        return True
    except Exception as exc:  # COMError, IndexError, or dxcam internals changed
        logger.info("DXGI Desktop Duplication unavailable on monitor %d: %s", monitor_index, exc)
        return False


class _DxcamGrabber:
    name = CaptureBackend.DXGI.value

    def __init__(self, region: Region, monitor_index: int) -> None:
        import dxcam

        camera = dxcam.create(output_idx=monitor_index, output_color="BGR")
        if not region.fits(camera.width, camera.height):
            camera.release()
            raise CaptureError(
                f"Region {region} exceeds monitor {monitor_index} bounds ({camera.width}x{camera.height})."
            )
        self._camera = camera
        self._ltrb = region.as_ltrb
        self.monitor_size = (camera.width, camera.height)

    def set_region(self, region: Region) -> None:
        if not region.fits(*self.monitor_size):
            raise CaptureError(
                f"Region {region} exceeds monitor bounds ({self.monitor_size[0]}x{self.monitor_size[1]})."
            )
        self._ltrb = region.as_ltrb

    def grab(self) -> np.ndarray | None:
        """Returns None when the desktop presented no new frame since the last call."""
        return self._camera.grab(region=self._ltrb)

    def close(self) -> None:
        self._camera.release()


# --------------------------------------------------------------------------- GDI fallback

_SRCCOPY = 0x00CC0020
_DIB_RGB_COLORS = 0
_BI_RGB = 0
_MONITORINFOF_PRIMARY = 0x1


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD), ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


def monitor_rects() -> list[tuple[int, int, int, int]]:
    """Physical monitor rectangles (l, t, r, b), primary first. Requires DPI awareness."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    rects: list[tuple[tuple[int, int, int, int], bool]] = []
    callback_type = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM
    )

    def on_monitor(hmonitor, _hdc, _rect, _lparam):
        info = _MONITORINFO(cbSize=ctypes.sizeof(_MONITORINFO))
        if user32.GetMonitorInfoW(hmonitor, ctypes.byref(info)):
            r = info.rcMonitor
            rects.append(((r.left, r.top, r.right, r.bottom), bool(info.dwFlags & _MONITORINFOF_PRIMARY)))
        return True

    user32.EnumDisplayMonitors(None, None, callback_type(on_monitor), 0)
    rects.sort(key=lambda item: not item[1])
    return [rect for rect, _ in rects]


def monitor_bounds(monitor_index: int = 0) -> tuple[int, int, int, int]:
    """Return (left, top, width, height) in physical pixels for monitor_index."""
    monitors = monitor_rects()
    if not 0 <= monitor_index < len(monitors):
        raise CaptureError(f"Monitor {monitor_index} not found ({len(monitors)} detected).")
    left, top, right, bottom = monitors[monitor_index]
    return left, top, right - left, bottom - top


class _GdiGrabber:
    """BitBlt-based ROI capture. Slower than DXGI but works where Desktop Duplication is unsupported."""

    name = CaptureBackend.GDI.value

    def __init__(self, region: Region, monitor_index: int) -> None:
        mon_left, mon_top, width, height = monitor_bounds(monitor_index)
        if not region.fits(width, height):
            raise CaptureError(f"Region {region} exceeds monitor {monitor_index} bounds ({width}x{height}).")

        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        self._user32.GetDC.argtypes = [wintypes.HWND]
        self._user32.GetDC.restype = wintypes.HDC
        self._user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        self._user32.ReleaseDC.restype = ctypes.c_int
        self._gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        self._gdi32.CreateCompatibleDC.restype = wintypes.HDC
        self._gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
        self._gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
        self._gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        self._gdi32.SelectObject.restype = wintypes.HGDIOBJ
        self._gdi32.BitBlt.argtypes = [
            wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD,
        ]
        self._gdi32.BitBlt.restype = wintypes.BOOL
        self._gdi32.GetDIBits.argtypes = [
            wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
            ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT,
        ]
        self._gdi32.GetDIBits.restype = ctypes.c_int
        self._gdi32.DeleteDC.argtypes = [wintypes.HDC]
        self._gdi32.DeleteDC.restype = wintypes.BOOL
        self._gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        self._gdi32.DeleteObject.restype = wintypes.BOOL
        self._mon_left, self._mon_top = mon_left, mon_top
        self._x, self._y = mon_left + region.left, mon_top + region.top
        self._w, self._h = region.width, region.height
        self.monitor_size = (width, height)

        self._screen_dc = self._user32.GetDC(None)
        self._mem_dc = self._gdi32.CreateCompatibleDC(self._screen_dc)
        self._bitmap = None
        self._old_bitmap = None
        self._allocate_bitmap(self._w, self._h)

    def _allocate_bitmap(self, width: int, height: int) -> None:
        if self._bitmap:
            if self._old_bitmap:
                self._gdi32.SelectObject(self._mem_dc, self._old_bitmap)
            self._gdi32.DeleteObject(self._bitmap)
            self._bitmap = None
            self._old_bitmap = None
        self._w, self._h = width, height
        self._bitmap = self._gdi32.CreateCompatibleBitmap(self._screen_dc, width, height)
        if not (self._screen_dc and self._mem_dc and self._bitmap):
            self.close()
            raise CaptureError("Could not allocate GDI capture resources.")
        self._old_bitmap = self._gdi32.SelectObject(self._mem_dc, self._bitmap)
        self._info = _BITMAPINFOHEADER(
            biSize=ctypes.sizeof(_BITMAPINFOHEADER), biWidth=width, biHeight=-height,  # top-down
            biPlanes=1, biBitCount=32, biCompression=_BI_RGB,
        )
        self._buffer = np.empty((height, width, 4), dtype=np.uint8)

    def set_region(self, region: Region) -> None:
        if not region.fits(*self.monitor_size):
            raise CaptureError(
                f"Region {region} exceeds monitor bounds ({self.monitor_size[0]}x{self.monitor_size[1]})."
            )
        self._x = self._mon_left + region.left
        self._y = self._mon_top + region.top
        if (region.width, region.height) != (self._w, self._h):
            self._allocate_bitmap(region.width, region.height)

    def grab(self) -> np.ndarray | None:
        if not self._gdi32.BitBlt(self._mem_dc, 0, 0, self._w, self._h,
                                  self._screen_dc, self._x, self._y, _SRCCOPY):
            logger.debug("BitBlt failed (secure desktop or display change?)")
            return None
        lines = self._gdi32.GetDIBits(
            self._mem_dc, self._bitmap, 0, self._h,
            self._buffer.ctypes.data_as(ctypes.c_void_p), ctypes.byref(self._info), _DIB_RGB_COLORS,
        )
        if lines != self._h:
            return None
        return cv2.cvtColor(self._buffer, cv2.COLOR_BGRA2BGR)

    def close(self) -> None:
        if getattr(self, "_mem_dc", None):
            if getattr(self, "_old_bitmap", None):
                self._gdi32.SelectObject(self._mem_dc, self._old_bitmap)
            self._gdi32.DeleteDC(self._mem_dc)
            self._mem_dc = None
        if getattr(self, "_bitmap", None):
            self._gdi32.DeleteObject(self._bitmap)
            self._bitmap = None
        if getattr(self, "_screen_dc", None):
            self._user32.ReleaseDC(None, self._screen_dc)
            self._screen_dc = None


# --------------------------------------------------------------------------- public API

class RegionCapture:
    """ROI capture with change detection. DXGI (dxcam) by default, GDI as fallback.

    Not thread-safe: create and use it from a single dedicated thread.
    """

    def __init__(
        self, region: Region, monitor_index: int = 0, backend: CaptureBackend = CaptureBackend.AUTO
    ) -> None:
        self._grabber = self._open_grabber(region, monitor_index, backend)
        self._detector = FrameChangeDetector()
        self.backend = self._grabber.name
        self.monitor_size = self._grabber.monitor_size
        logger.info(
            "Capture ready: backend=%s monitor=%d (%dx%d) region=%s",
            self.backend, monitor_index, *self.monitor_size, region,
        )

    @staticmethod
    def _open_grabber(region: Region, monitor_index: int, backend: CaptureBackend):
        if backend is not CaptureBackend.GDI:
            if _dxgi_duplication_supported(monitor_index):
                try:
                    return _DxcamGrabber(region, monitor_index)
                except CaptureError:
                    raise
                except Exception as exc:  # dxcam raises assorted exception types
                    if backend is CaptureBackend.DXGI:
                        raise CaptureError(f"DXGI capture failed: {exc}") from exc
                    logger.warning("DXGI capture failed (%s); falling back to GDI.", exc)
            elif backend is CaptureBackend.DXGI:
                raise CaptureError(
                    "DXGI Desktop Duplication is not supported here (common on hybrid-GPU laptops). "
                    "Use --capture gdi or auto."
                )
            else:
                logger.warning("DXGI Desktop Duplication unsupported; using GDI capture fallback.")
        return _GdiGrabber(region, monitor_index)

    def set_region(self, region: Region) -> None:
        """Update the capture ROI on the capture thread and reset change detection."""
        self._grabber.set_region(region)
        self._detector.reset()
        logger.info("Capture ROI updated: %s", region)

    def reset_detector(self) -> None:
        """Force the next frame after resuming from pause to be evaluated by OCR."""
        self._detector.reset()

    def grab_if_changed(self) -> np.ndarray | None:
        """Return the ROI as a BGR array if it changed since the last call, else None."""
        frame = self._grabber.grab()
        if frame is None:
            return None
        frame = np.ascontiguousarray(frame)
        return frame if self._detector.has_changed(frame) else None

    def close(self) -> None:
        grabber, self._grabber = self._grabber, None
        if grabber is not None:
            grabber.close()
