from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

UPSCALE_FACTOR = 2.0
PADDING_PX = 12
MASK_BACKGROUND = 255
MASK_FOREGROUND = 0

# OpenCV HSV ranges: H in [0, 179], S/V in [0, 255]
WHITE_HSV_LOW = (0, 0, 190)
WHITE_HSV_HIGH = (179, 60, 255)
YELLOW_HSV_LOW = (18, 90, 140)
YELLOW_HSV_HIGH = (38, 255, 255)

# Bright subtitle mode (White/Light-Gray + Yellow/Gold + local contrast Top-Hat)
BRIGHT_WHITE_HSV_LOW = (0, 0, 175)
BRIGHT_WHITE_HSV_HIGH = (179, 68, 255)
BRIGHT_YELLOW_HSV_LOW = (16, 85, 170)
BRIGHT_YELLOW_HSV_HIGH = (40, 255, 255)
TOPHAT_KERNEL_SIZE = 25
TOPHAT_MIN_CONTRAST = 42
DARK_OUTLINE_MAX_V = 95
MIN_COMPONENT_AREA_PX = 4

# Multi-frame temporal stabilization parameters
DEFAULT_TEMPORAL_WINDOW = 3
TEMPORAL_RESET_IOU_THRESHOLD = 0.60
TEMPORAL_MIN_FG_PIXELS = 12

_TOPHAT_KERNEL = cv2.getStructuringElement(
    cv2.MORPH_RECT, (TOPHAT_KERNEL_SIZE, TOPHAT_KERNEL_SIZE)
)
_OUTLINE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
_JITTER_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))


class ColorMode(str, Enum):
    GRAY = "gray"
    BRIGHT = "bright"
    WHITE = "white"
    YELLOW = "yellow"


@dataclass(frozen=True)
class PreprocessConfig:
    color_mode: ColorMode = ColorMode.GRAY
    scale: float = UPSCALE_FACTOR
    padding: int = PADDING_PX
    temporal_stabilize: bool = False


def extract_bright_foreground_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Isolate bright white/yellow subtitle strokes (255=foreground, 0=background).

    Combines HSV luminance/chroma gates with a morphological White Top-Hat local
    contrast filter and dark-outline detection so large bright background regions
    (sky, walls, glare) and tiny single-pixel speckles are suppressed without
    eroding thin character strokes.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, BRIGHT_WHITE_HSV_LOW, BRIGHT_WHITE_HSV_HIGH)
    yellow_mask = cv2.inRange(hsv, BRIGHT_YELLOW_HSV_LOW, BRIGHT_YELLOW_HSV_HIGH)
    color_candidates = cv2.bitwise_or(white_mask, yellow_mask)

    if not np.any(color_candidates):
        return color_candidates

    h_chan, s_chan, v_chan = cv2.split(hsv)
    # Channel-aware White Top-Hat subtracts smooth/wide (> TOPHAT_KERNEL_SIZE) bright regions:
    # - whiteness (V - S) isolates white/gray glyphs even against bright saturated skies.
    # - yellow_signal isolates yellow glyphs even against bright white/gray backgrounds.
    whiteness = cv2.subtract(v_chan, s_chan)
    white_tophat = cv2.subtract(
        whiteness, cv2.morphologyEx(whiteness, cv2.MORPH_OPEN, _TOPHAT_KERNEL)
    )
    yellow_hue_band = (h_chan >= BRIGHT_YELLOW_HSV_LOW[0]) & (h_chan <= BRIGHT_YELLOW_HSV_HIGH[0])
    yellow_signal = np.where(yellow_hue_band, np.minimum(v_chan, s_chan), np.uint8(0))
    yellow_tophat = cv2.subtract(
        yellow_signal, cv2.morphologyEx(yellow_signal, cv2.MORPH_OPEN, _TOPHAT_KERNEL)
    )

    white_contrast_ok = (white_mask > 0) & (white_tophat >= TOPHAT_MIN_CONTRAST)
    yellow_contrast_ok = (yellow_mask > 0) & (yellow_tophat >= TOPHAT_MIN_CONTRAST)

    # Also preserve bright candidates enclosed by a dark outline or drop shadow
    local_min = cv2.erode(v_chan, _OUTLINE_KERNEL)
    has_dark_outline = (color_candidates > 0) & (local_min <= DARK_OUTLINE_MAX_V) & (
        v_chan.astype(np.int16) - local_min.astype(np.int16) >= TOPHAT_MIN_CONTRAST
    )

    fg_mask = np.where(
        white_contrast_ok | yellow_contrast_ok | has_dark_outline,
        np.uint8(255),
        np.uint8(0),
    )

    # Remove isolated 1-pixel salt speckles without eroding thin strokes (dots/serifs >= 2 px)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    if num_labels <= 1:
        return fg_mask

    h, w = fg_mask.shape
    max_blob_area = int(h * w * 0.40)
    keep = np.zeros(num_labels, dtype=np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    valid_indices = np.where((areas >= MIN_COMPONENT_AREA_PX) & (areas <= max_blob_area))[0] + 1
    keep[valid_indices] = 255
    return keep[labels]


def _single_color_foreground_mask(frame_bgr: np.ndarray, mode: ColorMode) -> np.ndarray:
    """Return binary foreground mask (255=text, 0=background) for WHITE or YELLOW modes."""
    low, high = (
        (WHITE_HSV_LOW, WHITE_HSV_HIGH)
        if mode is ColorMode.WHITE
        else (YELLOW_HSV_LOW, YELLOW_HSV_HIGH)
    )
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, low, high)


def _foreground_mask_to_ocr_image(fg_mask: np.ndarray) -> np.ndarray:
    """Convert binary foreground mask (255=text) into dark-text-on-white-background uint8."""
    return np.where(fg_mask > 0, MASK_FOREGROUND, MASK_BACKGROUND).astype(np.uint8)


def _fast_median3_uint8(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Allocation-light exact pixel-wise median of three uint8 arrays."""
    return np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))


class TemporalStabilizer:
    """2-3 frame ring-buffer stabilizer that suppresses moving background noise without ghosting.

    Whenever the subtitle foreground mask changes significantly (new dialogue line, typewriter
    growth, or subtitle disappearance), the buffer resets immediately so two different lines
    are never blended together.
    """

    def __init__(
        self,
        window_size: int = DEFAULT_TEMPORAL_WINDOW,
        reset_iou_threshold: float = TEMPORAL_RESET_IOU_THRESHOLD,
        min_fg_pixels: int = TEMPORAL_MIN_FG_PIXELS,
    ) -> None:
        if not 2 <= window_size <= 5:
            raise ValueError("window_size must be between 2 and 5.")
        self._window_size = window_size
        self._reset_iou = reset_iou_threshold
        self._min_fg_pixels = min_fg_pixels
        self._fg_history: deque[np.ndarray] = deque(maxlen=window_size)
        self._gray_history: deque[np.ndarray] = deque(maxlen=window_size)
        self._last_mode: ColorMode | None = None
        self._last_shape: tuple[int, int] | None = None

    @property
    def buffer_len(self) -> int:
        return len(self._fg_history)

    def reset(self) -> None:
        self._fg_history.clear()
        self._gray_history.clear()
        self._last_shape = None

    def _should_reset(self, curr_fg: np.ndarray, mode: ColorMode) -> bool:
        h, w = curr_fg.shape[:2]
        if self._last_mode is not mode or self._last_shape != (h, w) or not self._fg_history:
            return True

        prev_fg = self._fg_history[-1]
        prev_count = int(np.count_nonzero(prev_fg))
        curr_count = int(np.count_nonzero(curr_fg))

        prev_has_text = prev_count >= self._min_fg_pixels
        curr_has_text = curr_count >= self._min_fg_pixels
        if prev_has_text != curr_has_text:
            return True
        if not curr_has_text:
            return False

        # Measure asymmetric core retention + overall dilated IoU to catch line transitions
        prev_dil = cv2.dilate(prev_fg, _JITTER_KERNEL) > 0
        curr_dil = cv2.dilate(curr_fg, _JITTER_KERNEL) > 0
        prev_bin = prev_fg > 0
        curr_bin = curr_fg > 0

        prev_retained = int(np.count_nonzero(prev_bin & curr_dil)) / max(1, prev_count)
        # If more than 35% of the previous subtitle's pixels vanished, the text changed!
        if prev_retained < 0.65:
            return True

        intersection = int(np.count_nonzero(curr_bin & prev_dil))
        union = prev_count + curr_count - min(prev_count, intersection)
        iou = intersection / max(1, union)
        return iou < self._reset_iou

    def stabilize_mask(self, curr_fg: np.ndarray, mode: ColorMode) -> np.ndarray:
        """Stabilize a binary foreground mask (255=text, 0=bg), stripping transient background motion."""
        if self._should_reset(curr_fg, mode):
            self.reset()
            self._last_mode = mode
            self._last_shape = curr_fg.shape[:2]
            self._fg_history.append(curr_fg)
            return curr_fg

        # Intersect current foreground with 1px-dilated historical masks:
        # 1) Only pixels present in curr_fg can survive -> zero ghosting of past frames.
        # 2) Moving background clutter absent in prior frames is eliminated immediately.
        stabilized = curr_fg.copy()
        for past_fg in self._fg_history:
            past_dilated = cv2.dilate(past_fg, _JITTER_KERNEL)
            stabilized = cv2.bitwise_and(stabilized, past_dilated)

        self._fg_history.append(curr_fg)
        return stabilized

    def stabilize_gray(self, frame_bgr: np.ndarray, gray: np.ndarray) -> np.ndarray:
        """Stabilize a grayscale frame using foreground-anchored buffer resets + temporal median."""
        curr_fg = extract_bright_foreground_mask(frame_bgr)
        if self._should_reset(curr_fg, ColorMode.GRAY):
            self.reset()
            self._last_mode = ColorMode.GRAY
            self._last_shape = gray.shape[:2]
            self._fg_history.append(curr_fg)
            self._gray_history.append(gray)
            return gray

        self._fg_history.append(curr_fg)
        self._gray_history.append(gray)
        if len(self._gray_history) >= 3:
            g0, g1, g2 = self._gray_history[-3], self._gray_history[-2], self._gray_history[-1]
            return _fast_median3_uint8(g0, g1, g2)
        if len(self._gray_history) == 2:
            g0, g1 = self._gray_history[0], self._gray_history[1]
            return ((g0.astype(np.uint16) + g1.astype(np.uint16)) >> 1).astype(np.uint8)
        return gray


def _border_fill_value(gray: np.ndarray) -> int:
    edges = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
    return int(np.median(edges))


def preprocess(
    frame_bgr: np.ndarray,
    config: PreprocessConfig,
    stabilizer: TemporalStabilizer | None = None,
) -> np.ndarray:
    """Mask/grayscale (+ optional temporal stabilization) -> 2x upscale -> 12px pad."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Expected a BGR image with shape (H, W, 3).")

    use_stabilizer = stabilizer is not None and config.temporal_stabilize

    if config.color_mode is ColorMode.GRAY:
        image = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if use_stabilizer:
            assert stabilizer is not None
            image = stabilizer.stabilize_gray(frame_bgr, image)
    else:
        if config.color_mode is ColorMode.BRIGHT:
            fg_mask = extract_bright_foreground_mask(frame_bgr)
        else:
            fg_mask = _single_color_foreground_mask(frame_bgr, config.color_mode)

        if use_stabilizer:
            assert stabilizer is not None
            fg_mask = stabilizer.stabilize_mask(fg_mask, config.color_mode)
        image = _foreground_mask_to_ocr_image(fg_mask)

    if config.scale != 1.0:
        image = cv2.resize(
            image, None, fx=config.scale, fy=config.scale, interpolation=cv2.INTER_CUBIC
        )

    if config.padding > 0:
        fill = (
            MASK_BACKGROUND
            if config.color_mode is not ColorMode.GRAY
            else _border_fill_value(image)
        )
        image = cv2.copyMakeBorder(
            image,
            config.padding,
            config.padding,
            config.padding,
            config.padding,
            cv2.BORDER_CONSTANT,
            value=fill,
        )
    return image
