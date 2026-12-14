from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from core.capture import Region
from core.debounce import SegmentReady
from core.ocr import OcrUnavailableError, RapidOcrEngine, create_ocr_engine, is_rapidocr_available
from core.router import TranslationRouter, build_providers_from_settings
from core.zero_cost_filter import ZeroCostFilter
from main import (
    OVERLAY_WARN_ERROR,
    OVERLAY_WARN_NO_KEY,
    configure_logging,
    handle_events,
)
from providers.base import BaseProvider, ProviderError, ProviderTier
from ui.overlay import OverlayStyle, SubtitleOverlay
from ui.region_selector import LayoutSettings, load_layout_settings, save_layout_settings
from ui.settings_window import (
    AppSettings,
    SettingsWindow,
    SystemTrayController,
    delete_game_profile,
    list_game_profiles,
    load_app_settings,
    load_profile_glossary_dict,
    save_app_settings,
    save_profile_glossary_dict,
    validate_profile_name,
)


class _DummyOverlay:
    def __init__(self) -> None:
        self.last_text = ""

    def set_text(self, text: str) -> None:
        self.last_text = text

    def clear_text(self) -> None:
        self.last_text = ""


class _AlwaysFailProvider(BaseProvider):
    def __init__(self) -> None:
        super().__init__(name="broken-api", tier=ProviderTier.CONTEXT)

    async def _do_translate(self, text: str, system_prompt: str = "", glossary=None) -> str:
        raise ProviderError("broken-api HTTP 500", status_code=500)


class Phase5SettingsAndOcrTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv[:1])

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.settings_path = self.base / "user_settings.json"
        self.profiles_dir = self.base / "profiles"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_profile_name_validation_blocks_path_traversal(self) -> None:
        self.assertEqual(validate_profile_name("elden_ring-1"), "elden_ring-1")
        for unsafe in ("../secret", "..\\secret", "bad/name", "bad name", "", "a" * 50):
            with self.assertRaises(ValueError):
                validate_profile_name(unsafe)

    async def test_app_settings_strips_whitespace_and_preserves_env_fallback(self) -> None:
        layout = LayoutSettings(
            monitor=0,
            ocr_region=Region(120, 800, 900, 110),
            overlay_region=Region(120, 680, 900, 110),
            overlay_style=OverlayStyle.OUTLINE,
        )
        save_layout_settings(layout, self.settings_path)

        cfg = AppSettings(
            source_lang="  en-US ",
            target_lang=" tr ",
            ocr_engine="winrt",
            color_mode="white",
            overlay_style="outline",
            font_size=24,
            fps=15,
            strategy="bounded_window",
            active_profile="witcher3",
        )
        # Paste whitespace around key, URL, and model; leave gemini blank ("   ") to test .env fallback
        cfg.providers["nvidia_nim"]["api_key"] = "  nvapi-unit-test-dummy \n"
        cfg.providers["nvidia_nim"]["base_url"] = "  https://integrate.api.nvidia.com/v1  "
        cfg.providers["nvidia_nim"]["model"] = "  nvidia/nemotron-3.5-super-vl-120b-a12b \t"
        cfg.providers["gemini"]["api_key"] = "   "
        save_app_settings(cfg, self.settings_path)

        reloaded_cfg = load_app_settings(self.settings_path)
        reloaded_layout = load_layout_settings(self.settings_path)
        self.assertEqual(reloaded_cfg.source_lang, "en-US")
        self.assertEqual(reloaded_cfg.target_lang, "tr")
        self.assertEqual(reloaded_cfg.providers["nvidia_nim"]["api_key"], "nvapi-unit-test-dummy")
        self.assertEqual(
            reloaded_cfg.providers["nvidia_nim"]["base_url"],
            "https://integrate.api.nvidia.com/v1",
        )
        self.assertEqual(
            reloaded_cfg.providers["nvidia_nim"]["model"],
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
        )
        self.assertEqual(reloaded_cfg.providers["gemini"]["api_key"], "")
        self.assertEqual(reloaded_layout.ocr_region, Region(120, 800, 900, 110))

        # Empty string "" in user_settings.json must NOT override a non-empty .env key
        with patch.dict(os.environ, {"GEMINI_API_KEY": "  env-gemini-secret-key  "}, clear=False):
            built = build_providers_from_settings(reloaded_cfg.providers)
            names = [p.name for p in built]
            self.assertIn("gemini", names)
            for p in built:
                await p.aclose()

    def test_game_profile_glossary_crud(self) -> None:
        save_profile_glossary_dict(
            "elden_ring",
            {"Tarnished": "Lekeli", "Grace": "Lütuf"},
            self.profiles_dir,
        )
        self.assertIn("elden_ring", list_game_profiles(self.profiles_dir))
        loaded = load_profile_glossary_dict("elden_ring", self.profiles_dir)
        self.assertEqual(loaded, {"Tarnished": "Lekeli", "Grace": "Lütuf"})

        self.assertTrue(delete_game_profile("elden_ring", self.profiles_dir))
        self.assertNotIn("elden_ring", list_game_profiles(self.profiles_dir))
        with self.assertRaises(ValueError):
            delete_game_profile("default", self.profiles_dir)

    def test_provider_builder_rejects_unsafe_non_https_remote_urls(self) -> None:
        providers = build_providers_from_settings(
            {
                "openai": {
                    "api_key": "sk-dummy",
                    "base_url": "http://evil.example.com/v1",
                    "model": "gpt-4o-mini",
                }
            }
        )
        oai = next(p for p in providers if p.name == "openai")
        self.assertEqual(getattr(oai, "base_url", ""), "https://api.openai.com/v1")

    def test_rapidocr_lazy_loading_does_not_crash_when_missing(self) -> None:
        if not is_rapidocr_available():
            with self.assertRaises(OcrUnavailableError):
                create_ocr_engine("rapidocr")
        else:
            engine = RapidOcrEngine()
            engine.close()

    def test_settings_window_taskbar_flags_close_exit_and_paused_overlay_stay_hidden(self) -> None:
        initial = AppSettings()
        win = SettingsWindow(
            settings=initial,
            translation_running=True,
            settings_path=self.settings_path,
            profiles_dir=self.profiles_dir,
        )
        tray = SystemTrayController(translation_running=True)

        # Window must have standard Window + Minimize + Close flags for Taskbar & Alt+Tab
        flags = win.windowFlags()
        self.assertTrue(bool(flags & Qt.WindowType.Window))
        self.assertTrue(bool(flags & Qt.WindowType.WindowMinimizeButtonHint))
        self.assertTrue(bool(flags & Qt.WindowType.WindowCloseButtonHint))

        # Start/Stop state synchronization across Window & Tray
        toggled: list[int] = []
        win.toggle_translation_requested.connect(lambda: toggled.append(1))
        win._toggle_run_btn.click()
        self.assertEqual(len(toggled), 1)

        win.set_translation_running(False)
        tray.set_translation_running(False)
        self.assertFalse(win.is_translation_running)
        self.assertIn("Başlat", win._toggle_run_btn.text())
        self.assertIn("Başlat", tray._act_toggle_run.text())

        # Hidden overlay (paused state) must stay hidden even when F9 selector updates its region
        ov = SubtitleOverlay(Region(100, 100, 500, 90), 0, OverlayStyle.BAND)
        ov.hide()
        self.assertFalse(ov.isVisible())
        ov.set_region(Region(120, 140, 520, 95), 0)
        self.assertFalse(ov.isVisible())
        ov.close()

        # Save settings keeps window open and strips pasted API keys
        saved_events: list[AppSettings] = []
        win.settings_saved.connect(saved_events.append)
        win.show()
        win._font_spin.setValue(26)
        win._nim_key_edit.setText("   nvapi-trimmed   ")
        win._glossary_editor.setPlainText(json.dumps({"Witcher": "Efsunger"}))
        win._on_save_clicked()

        self.assertTrue(win.isVisible())
        self.assertEqual(len(saved_events), 1)
        self.assertEqual(saved_events[0].providers["nvidia_nim"]["api_key"], "nvapi-trimmed")

        # Clicking X (close) emits window_closed to terminate the full application cleanly
        closed_signals: list[int] = []
        win.window_closed.connect(lambda: closed_signals.append(1))
        win.close()
        self.assertEqual(len(closed_signals), 1)
        self.assertFalse(win.isVisible())

        tray.close()

    async def test_explicit_overlay_warnings_and_app_log_on_missing_key_or_api_error(self) -> None:
        log_path = self.base / "app.log"
        configure_logging(verbose=False, log_file=log_path)

        db_path = self.base / "cache.db"
        zero_cost = ZeroCostFilter(game_profile="err_test", db_path=db_path)
        overlay = _DummyOverlay()
        bg_tasks: set[asyncio.Task] = set()
        event = SegmentReady(
            text="A mysterious voice echoes across the dark valley.",
            full_text="A mysterious voice echoes across the dark valley.",
            line_id=1,
            early=False,
        )

        try:
            # Case 1: No providers configured -> [API Anahtarı Gerekli — Ayarları Aç]
            empty_router = TranslationRouter(providers=[])
            handle_events([event], overlay, zero_cost, empty_router, bg_tasks)  # type: ignore[arg-type]
            self.assertEqual(overlay.last_text, OVERLAY_WARN_NO_KEY)

            # Case 2: All providers fail -> [Çeviri Hatası] and logged to app.log
            broken_prov = _AlwaysFailProvider()
            failing_router = TranslationRouter(providers=[broken_prov])
            handle_events([event], overlay, zero_cost, failing_router, bg_tasks)  # type: ignore[arg-type]
            if bg_tasks:
                await asyncio.gather(*list(bg_tasks))
            self.assertEqual(overlay.last_text, OVERLAY_WARN_ERROR)
            await failing_router.aclose()

            # Flush & close file handlers before TempDir cleanup on Windows
            import logging

            for h in list(logging.getLogger().handlers):
                h.flush()
                h.close()
            logging.getLogger().handlers.clear()

            log_contents = log_path.read_text(encoding="utf-8")
            self.assertIn("No API provider configured", log_contents)
            self.assertIn("Translation failed across all configured providers", log_contents)
        finally:
            zero_cost.close()


if __name__ == "__main__":
    unittest.main()
