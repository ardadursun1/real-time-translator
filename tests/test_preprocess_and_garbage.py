from __future__ import annotations

import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from core.debounce import DebounceConfig, SegmentReady, SubtitleDebouncer
from core.i18n import set_language
from core.ocr.base import BaseOCR, filter_ocr_garbage, sanitize_text
from core.ocr.rapid_ocr import RapidOcrEngine
from core.preprocess import (
    MASK_BACKGROUND,
    MASK_FOREGROUND,
    PADDING_PX,
    ColorMode,
    PreprocessConfig,
    TemporalStabilizer,
    extract_bright_foreground_mask,
    preprocess,
)
from ui.settings_window import AppSettings, SettingsWindow, load_app_settings


class _StubOcr(BaseOCR):
    name = "stub"

    def __init__(self, raw_response: str) -> None:
        self._raw = raw_response

    async def _recognize(self, image: np.ndarray) -> str:
        return self._raw


def _draw_outlined_text(
    canvas_bgr: np.ndarray,
    text: str,
    org: tuple[int, int],
    fg_bgr: tuple[int, int, int],
    outline_bgr: tuple[int, int, int] = (15, 15, 15),
    scale: float = 0.8,
    thickness: int = 2,
) -> None:
    cv2.putText(
        canvas_bgr,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        outline_bgr,
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas_bgr,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        fg_bgr,
        thickness,
        cv2.LINE_AA,
    )


class BrightSubtitleMaskAndStabilizerTests(unittest.TestCase):
    def test_bright_mask_isolates_white_and_yellow_text_and_suppresses_noisy_backgrounds(self) -> None:
        h, w = 110, 460
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        # Left third: bright white/gray cloud glare (wide smooth bright background)
        frame[:, :150] = (232, 232, 232)
        # Middle third: bright saturated blue sky
        frame[:, 150:310] = (240, 170, 45)
        # Right third: colorful noisy foliage/fire background + 1-pixel salt speckles
        rng = np.random.default_rng(42)
        frame[:, 310:] = rng.integers(30, 160, size=(h, w - 310, 3), dtype=np.uint8)
        frame[10, 330] = (250, 250, 250)  # isolated 1-px salt noise
        frame[15, 420] = (20, 240, 250)   # isolated 1-px yellow speckle

        # Draw white outlined subtitle on top row and yellow subtitle on bottom row (with thin 'i'/'!' dots)
        _draw_outlined_text(frame, "WHITE SUB! i.", (25, 45), fg_bgr=(248, 248, 248))
        cv2.putText(
            frame,
            "YELLOW SUB! i.",
            (25, 92),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (15, 230, 250),  # bright yellow in BGR (no outline even over bright glare!)
            2,
            cv2.LINE_AA,
        )

        fg_mask = extract_bright_foreground_mask(frame)
        self.assertEqual(fg_mask.shape, (h, w))

        # Wide bright cloud glare outside subtitle rows must be suppressed
        self.assertEqual(int(np.count_nonzero(fg_mask[4:18, 10:140])), 0)
        # Wide bright blue sky outside subtitle rows must be suppressed
        self.assertEqual(int(np.count_nonzero(fg_mask[4:18, 160:300])), 0)
        # Isolated 1-pixel speckles must be cleaned up
        self.assertEqual(int(fg_mask[10, 330]), 0)
        self.assertEqual(int(fg_mask[15, 420]), 0)

        # Both white and yellow subtitle bands must contain strong foreground strokes
        white_band_pixels = int(np.count_nonzero(fg_mask[22:52, 20:220]))
        yellow_band_pixels = int(np.count_nonzero(fg_mask[68:98, 20:240]))
        self.assertGreater(white_band_pixels, 200)
        self.assertGreater(yellow_band_pixels, 200)

        # Full preprocess output must apply 2x upscale + 12px white padding cleanly
        cfg = PreprocessConfig(color_mode=ColorMode.BRIGHT)
        out = preprocess(frame, cfg)
        self.assertEqual(out.shape, (h * 2 + PADDING_PX * 2, w * 2 + PADDING_PX * 2))
        self.assertEqual(int(out[0, 0]), MASK_BACKGROUND)
        self.assertIn(MASK_FOREGROUND, np.unique(out))

    def test_temporal_stabilizer_suppresses_moving_clutter_while_keeping_static_subtitle(self) -> None:
        h, w = 90, 360
        stabilizer = TemporalStabilizer(window_size=3)
        cfg = PreprocessConfig(color_mode=ColorMode.BRIGHT, scale=1.0, padding=0, temporal_stabilize=True)

        # Moving bright spark positions across 3 consecutive frames (far enough apart not to overlap)
        spark_xs = (30, 180, 310)
        outputs: list[np.ndarray] = []
        for sx in spark_xs:
            frame = np.full((h, w, 3), 35, dtype=np.uint8)
            _draw_outlined_text(frame, "Hold steady!", (50, 58), fg_bgr=(245, 245, 245))
            # Small transient bright spark/debris in the background (6x4 px)
            frame[12:16, sx : sx + 6] = (250, 250, 250)
            outputs.append(preprocess(frame, cfg, stabilizer=stabilizer))

        self.assertEqual(stabilizer.buffer_len, 3)
        final_img = outputs[-1]

        # All transient background sparks (at x=30, 180, and even current frame x=310!) must be erased
        for sx in spark_xs:
            spark_patch = final_img[12:16, sx : sx + 6]
            self.assertTrue(
                np.all(spark_patch == MASK_BACKGROUND),
                f"Transient background spark at x={sx} should be suppressed",
            )

        # Static subtitle pixels remain dark foreground
        subtitle_fg_pixels = int(np.count_nonzero(final_img[32:66, 45:280] == MASK_FOREGROUND))
        self.assertGreater(subtitle_fg_pixels, 250)

    def test_temporal_stabilizer_resets_on_subtitle_change_without_ghosting(self) -> None:
        h, w = 100, 400
        stabilizer = TemporalStabilizer(window_size=3)
        cfg = PreprocessConfig(color_mode=ColorMode.BRIGHT, scale=1.0, padding=0, temporal_stabilize=True)

        # Feed 3 frames of Sentence A placed on the upper line
        frame_a = np.full((h, w, 3), 30, dtype=np.uint8)
        _draw_outlined_text(frame_a, "First sentence here", (20, 36), fg_bgr=(245, 245, 245))
        for _ in range(3):
            preprocess(frame_a, cfg, stabilizer=stabilizer)
        self.assertEqual(stabilizer.buffer_len, 3)

        # Switch immediately to Sentence B on the lower line
        frame_b = np.full((h, w, 3), 30, dtype=np.uint8)
        _draw_outlined_text(frame_b, "Completely new dialogue", (20, 82), fg_bgr=(25, 230, 250))
        out_b = preprocess(frame_b, cfg, stabilizer=stabilizer)

        # Buffer MUST have reset immediately to length 1
        self.assertEqual(stabilizer.buffer_len, 1)

        # Upper region where Sentence A lived must have ZERO ghost foreground pixels
        upper_ghost_pixels = int(np.count_nonzero(out_b[10:48, :] == MASK_FOREGROUND))
        self.assertEqual(upper_ghost_pixels, 0)

        # Lower region with Sentence B must be intact on the very first transition frame
        lower_b_pixels = int(np.count_nonzero(out_b[56:92, :] == MASK_FOREGROUND))
        self.assertGreater(lower_b_pixels, 250)


class DeterministicOcrGarbageFilterTests(unittest.IsolatedAsyncioTestCase):
    def test_garbage_filter_drops_symbol_and_single_char_noise(self) -> None:
        garbage_inputs = [
            "|||",
            "...---",
            "~^*%",
            "| _ ■ □",
            "x",
            "l",
            "I",
            "| a |",
            "~e",
            "......------ab------......",
            "~^*%ab$#@",
            "?!",
            "---",
        ]
        for raw in garbage_inputs:
            cleaned = filter_ocr_garbage(sanitize_text(raw))
            self.assertEqual(cleaned, "", f"Expected garbage {raw!r} to be filtered out, got {cleaned!r}")

    def test_garbage_filter_trims_frame_artifacts_and_preserves_valid_short_and_unicode_lines(self) -> None:
        valid_cases = [
            ("| Hello there! ■ _", "Hello there!"),
            (". Wait for me! ,", "Wait for me!"),
            ("No.", "No."),
            ("OK", "OK"),
            ("Wait!", "Wait!"),
            ("...No...", "...No..."),
            ("[E]", "[E]"),
            ("(F)", "(F)"),
            ("420", "420"),
            ("7", "7"),
            ("+50%", "+50%"),
            ("Şimdi gel!", "Şimdi gel!"),
            ("Öyle mi?", "Öyle mi?"),
            ("Çıkış", "Çıkış"),
            ("İyi şanslar, dikkat et.", "İyi şanslar, dikkat et."),
        ]
        for raw, expected in valid_cases:
            cleaned = filter_ocr_garbage(sanitize_text(raw))
            self.assertEqual(cleaned, expected, f"Failed on valid input {raw!r}")

    async def test_filtered_garbage_logs_at_debug_and_never_emits_debouncer_segment(self) -> None:
        dummy_img = np.full((32, 64), 255, dtype=np.uint8)
        ocr = _StubOcr("||| ■ ~^*%")
        debouncer = SubtitleDebouncer(DebounceConfig(stable_ms=100, grace_ms=100))

        with self.assertLogs("core.ocr.base", level=logging.DEBUG) as captured_logs:
            text = await ocr.extract_text(dummy_img)

        self.assertEqual(text, "")
        self.assertTrue(any("Filtered OCR garbage" in line for line in captured_logs.output))

        # Feed filtered empty results over several ticks: must never emit SegmentReady (no error trigger)
        events = []
        for step in range(5):
            events.extend(debouncer.update(text, step * 0.1))
        self.assertFalse(any(isinstance(ev, SegmentReady) for ev in events))

    def test_rapidocr_filters_low_confidence_and_noisy_boxes(self) -> None:
        fake_rapid_cls = MagicMock()
        fake_instance = MagicMock()
        fake_instance.return_value = (
            [
                # Low-confidence background artifact -> dropped
                ([[0, 5], [20, 5], [20, 15], [0, 15]], "|||", 0.92),
                ([[0, 8], [20, 8], [20, 18], [0, 18]], "noise words", 0.35),
                # Weak 2-char background false positive (< 0.70 short-fragment threshold) -> dropped
                ([[0, 10], [20, 10], [20, 20], [0, 20]], "lI", 0.58),
                # Real subtitle line -> kept and border-trimmed
                ([[0, 40], [200, 40], [200, 65], [0, 65]], "| Stay behind me! ■", 0.96),
            ],
            None,
        )
        fake_rapid_cls.return_value = fake_instance

        with patch.dict(sys.modules, {"rapidocr_onnxruntime": MagicMock(RapidOCR=fake_rapid_cls)}):
            engine = RapidOcrEngine()
            out = engine._recognize_sync(np.zeros((80, 240), dtype=np.uint8))
            engine.close()

        self.assertEqual(out, "Stay behind me!")


class SettingsBackwardsCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv[:1])

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.settings_path = self.base / "user_settings.json"
        self.profiles_dir = self.base / "profiles"

    def tearDown(self) -> None:
        set_language("auto")
        self._tmp.cleanup()

    def test_legacy_config_missing_temporal_stabilization_loads_safe_defaults_and_roundtrips(self) -> None:
        # Simulate v1.0 user_settings.json without temporal_stabilization key
        legacy_payload = {
            "ui_language": "en",
            "source_lang": "en-US",
            "target_lang": "tr",
            "ocr_engine": "winrt",
            "color_mode": "gray",
            "fps": 12,
        }
        self.settings_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

        loaded_legacy = load_app_settings(self.settings_path)
        self.assertEqual(loaded_legacy.color_mode, "gray")
        self.assertFalse(loaded_legacy.temporal_stabilization)

        # Open SettingsWindow, select Bright Subtitle Mask + Temporal Stabilization, verify EN/TR & save
        set_language("en")
        win = SettingsWindow(
            settings=loaded_legacy,
            settings_path=self.settings_path,
            profiles_dir=self.profiles_dir,
        )
        try:
            bright_idx = win._color_combo.findData(ColorMode.BRIGHT.value)
            self.assertGreaterEqual(bright_idx, 0)
            self.assertEqual(
                win._color_combo.itemText(bright_idx),
                "Bright Subtitle Mask (White/Yellow — Best for Video & Noisy BG)",
            )

            set_language("tr")
            self.assertEqual(
                win._color_combo.itemText(bright_idx),
                "Parlak Altyazı Maskesi (Beyaz/Sarı — Video ve Hareketli Arka Plan)",
            )

            win._color_combo.setCurrentIndex(bright_idx)
            win._temporal_stab_chk.setChecked(True)
            win._on_save_clicked()

            reloaded = load_app_settings(self.settings_path)
            self.assertEqual(reloaded.color_mode, ColorMode.BRIGHT.value)
            self.assertTrue(reloaded.temporal_stabilization)
        finally:
            win.force_close()


if __name__ == "__main__":
    unittest.main()
