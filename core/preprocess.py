from __future__ import annotations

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


class ColorMode(str, Enum):
    GRAY = "gray"
    WHITE = "white"
    YELLOW = "yellow"


@dataclass(frozen=True)
class PreprocessConfig:
    color_mode: ColorMode = ColorMode.GRAY
    scale: float = UPSCALE_FACTOR
    padding: int = PADDING_PX


def _color_mask(frame_bgr: np.ndarray, mode: ColorMode) -> np.ndarray:
    """Return dark text on a white background, keeping only pixels of the subtitle colour."""
    low, high = (WHITE_HSV_LOW, WHITE_HSV_HIGH) if mode is ColorMode.WHITE else (YELLOW_HSV_LOW, YELLOW_HSV_HIGH)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, low, high)
    return np.where(mask > 0, MASK_FOREGROUND, MASK_BACKGROUND).astype(np.uint8)


def _border_fill_value(gray: np.ndarray) -> int:
    edges = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
    return int(np.median(edges))


def preprocess(frame_bgr: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """Mask/grayscale -> upscale -> pad. Returns a single-channel uint8 image."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Expected a BGR image with shape (H, W, 3).")

    if config.color_mode is ColorMode.GRAY:
        image = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        image = _color_mask(frame_bgr, config.color_mode)

    if config.scale != 1.0:
        image = cv2.resize(
            image, None, fx=config.scale, fy=config.scale, interpolation=cv2.INTER_CUBIC
        )

    if config.padding > 0:
        fill = MASK_BACKGROUND if config.color_mode is not ColorMode.GRAY else _border_fill_value(image)
        image = cv2.copyMakeBorder(
            image, config.padding, config.padding, config.padding, config.padding,
            cv2.BORDER_CONSTANT, value=fill,
        )
    return image
