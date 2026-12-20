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
from core.i18n import get_language, resolve_locales_dir, resolve_ui_language, set_language, t
from core.ocr import OcrUnavailableError, RapidOcrEngine, create_ocr_engine, is_rapidocr_available
from core.router import TranslationRouter, build_providers_from_settings
from core.zero_cost_filter import ZeroCostFilter
from main import (
    INITIAL_TRANSLATION_RUNNING,
    configure_logging,
    handle_events,
)
from providers.base import BaseProvider, ProviderError, ProviderTier
from ui.overlay import OverlayStyle, SubtitleOverlay
from ui.region_selector import (
    LayoutSettings,
    RegionSelectorController,
    load_layout_settings,
    save_layout_settings,
)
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
        set_language("tr")

    def tearDown(self) -> None:
        set_language("auto")
        self._tmp.cleanup()

    def test_locale_catalogs_have_identical_keys_and_auto_detection_works(self) -> None:
        locales_dir = resolve_locales_dir()
        en_data = json.loads((locales_dir / "en.json").read_text(encoding="utf-8"))
        tr_data = json.loads((locales_dir / "tr.json").read_text(encoding="utf-8"))
        self.assertEqual(set(en_data.keys()), set(tr_data.keys()))

        # System locale auto-detection: Turkish OS -> 'tr', all other OS locales -> 'en'
        self.assertEqual(resolve_ui_language("auto", system_locale_name="tr_TR"), "tr")
        self.assertEqual(resolve_ui_language(None, system_locale_name="tr-TR"), "tr")
        self.assertEqual(resolve_ui_language("auto", system_locale_name="en_US"), "en")
        self.assertEqual(resolve_ui_language("auto", system_locale_name="de_DE"), "en")
        self.assertEqual(resolve_ui_language("auto", system_locale_name="ja_JP"), "en")

        # Explicit override ignores OS locale
        self.assertEqual(resolve_ui_language("en", system_locale_name="tr_TR"), "en")
        self.assertEqual(resolve_ui_language("tr", system_locale_name="en_US"), "tr")

        # Verify general-purpose naming & Qt mnemonic '&&' escapes on mnemonic-bearing widgets
        self.assertEqual(
            en_data["app.window_title"],
            "Real-Time Subtitle Translator — Control & Settings",
        )
        self.assertEqual(en_data["tab.profiles"], "Profile && Glossary")
        self.assertEqual(tr_data["tab.profiles"], "Profil ve Sözlük")
        self.assertEqual(en_data["group.lang_ocr"], "Language && OCR Settings")
        self.assertEqual(
            en_data["group.routing_overlay"],
            "Multi-API Orchestration && Overlay Appearance",
        )
        self.assertEqual(en_data["btn.save_apply"], "Save && Apply")
        self.assertEqual(en_data["label.source_lang"], "Source Language (Screen):")
        self.assertEqual(tr_data["label.source_lang"], "Kaynak Dil (Ekran):")

    def test_live_language_switching_updates_window_tray_and_selector_without_restart(self) -> None:
        set_language("en")
        layout = LayoutSettings(
            monitor=0,
            ocr_region=Region(100, 700, 800, 100),
            overlay_region=Region(100, 580, 800, 100),
        )
        win = SettingsWindow(
            settings=AppSettings(ui_language="en"),
            settings_path=self.settings_path,
            profiles_dir=self.profiles_dir,
        )
        tray = SystemTrayController()
        selector = RegionSelectorController(layout, on_commit=lambda _: None, settings_path=self.settings_path)

        try:
            self.assertEqual(get_language(), "en")
            self.assertIn("Start Translation", win._toggle_run_btn.text())
            self.assertIn("Start Translation", tray._act_toggle_run.text())
            self.assertEqual(selector.ocr_box._title, "OCR READING BOX")

            # Switch UI language ComboBox to Turkish ('tr') live
            idx_tr = win._ui_lang_combo.findData("tr")
            win._ui_lang_combo.setCurrentIndex(idx_tr)

            self.assertEqual(get_language(), "tr")
            self.assertIn("Çeviriyi Başlat", win._toggle_run_btn.text())
            self.assertIn("Çeviriyi Başlat", tray._act_toggle_run.text())
            self.assertEqual(selector.ocr_box._title, "OCR OKUMA KUTUSU")

            # Save persists ui_language="tr" to user_settings.json
            win._on_save_clicked()
            reloaded = load_app_settings(self.settings_path)
            self.assertEqual(reloaded.ui_language, "tr")
        finally:
            selector.close()
            tray.close()
            win.force_close()

    def test_paused_startup_by_default(self) -> None:
        self.assertFalse(INITIAL_TRANSLATION_RUNNING)
        set_language("en")
        win = SettingsWindow(
            settings=AppSettings(ui_language="en"),
            settings_path=self.settings_path,
            profiles_dir=self.profiles_dir,
        )
        tray = SystemTrayController()
        ov = SubtitleOverlay(Region(100, 100, 500, 90), 0, OverlayStyle.BAND, visible=INITIAL_TRANSLATION_RUNNING)
        try:
            self.assertFalse(win.is_translation_running)
            self.assertIn("Stopped", win._status_label.text())
            self.assertIn("Start Translation", win._toggle_run_btn.text())
            self.assertIn("Start Translation", tray._act_toggle_run.text())
            self.assertFalse(ov.isVisible())
        finally:
            ov.close()
            tray.close()
            win.force_close()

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
            ui_language=" en ",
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
        cfg.providers["nvidia_nim"]["api_key"] = "  nvapi-unit-test-dummy \n"
        cfg.providers["nvidia_nim"]["base_url"] = "  https://integrate.api.nvidia.com/v1  "
        cfg.providers["nvidia_nim"]["model"] = "  nvidia/nemotron-3.5-super-vl-120b-a12b \t"
        cfg.providers["gemini"]["api_key"] = "   "
        save_app_settings(cfg, self.settings_path)

        reloaded_cfg = load_app_settings(self.settings_path)
        reloaded_layout = load_layout_settings(self.settings_path)
        self.assertEqual(reloaded_cfg.ui_language, "en")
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
        set_language("tr")
        initial = AppSettings(ui_language="tr")
        win = SettingsWindow(
            settings=initial,
            translation_running=True,
            settings_path=self.settings_path,
            profiles_dir=self.profiles_dir,
        )
        tray = SystemTrayController(translation_running=True)

        flags = win.windowFlags()
        self.assertTrue(bool(flags & Qt.WindowType.Window))
        self.assertTrue(bool(flags & Qt.WindowType.WindowMinimizeButtonHint))
        self.assertTrue(bool(flags & Qt.WindowType.WindowCloseButtonHint))

        toggled: list[int] = []
        win.toggle_translation_requested.connect(lambda: toggled.append(1))
        win._toggle_run_btn.click()
        self.assertEqual(len(toggled), 1)

        win.set_translation_running(False)
        tray.set_translation_running(False)
        self.assertFalse(win.is_translation_running)
        self.assertIn("Başlat", win._toggle_run_btn.text())
        self.assertIn("Başlat", tray._act_toggle_run.text())

        ov = SubtitleOverlay(Region(100, 100, 500, 90), 0, OverlayStyle.BAND)
        ov.hide()
        self.assertFalse(ov.isVisible())
        ov.set_region(Region(120, 140, 520, 95), 0)
        self.assertFalse(ov.isVisible())
        ov.close()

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
            # Verify localized warning in English first, then Turkish
            set_language("en")
            empty_router = TranslationRouter(providers=[])
            handle_events([event], overlay, zero_cost, empty_router, bg_tasks)  # type: ignore[arg-type]
            self.assertEqual(overlay.last_text, "[API Key Required — Open Settings]")

            set_language("tr")
            handle_events([event], overlay, zero_cost, empty_router, bg_tasks)  # type: ignore[arg-type]
            self.assertEqual(overlay.last_text, t("overlay.warn_no_key"))

            broken_prov = _AlwaysFailProvider()
            failing_router = TranslationRouter(providers=[broken_prov])
            handle_events([event], overlay, zero_cost, failing_router, bg_tasks)  # type: ignore[arg-type]
            if bg_tasks:
                await asyncio.gather(*list(bg_tasks))
            self.assertEqual(overlay.last_text, t("overlay.warn_error"))
            await failing_router.aclose()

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

    def test_no_local_variable_shadows_i18n_t_function(self) -> None:
        """Guard against UnboundLocalError caused by assigning 't' inside functions calling t(...)."""
        import ast

        checked_files = (
            Path("main.py"),
            Path("ui/settings_window.py"),
            Path("ui/region_selector.py"),
            Path("ui/ocr_preview.py"),
        )
        for path in checked_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    calls_t = any(
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == "t"
                        for sub in ast.walk(node)
                    )
                    if not calls_t:
                        continue
                    assigned_names = {
                        sub.id
                        for sub in ast.walk(node)
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store)
                    }
                    self.assertNotIn(
                        "t",
                        assigned_names,
                        f"Local variable 't' shadows i18n t() in {path}:{node.name}",
                    )


if __name__ == "__main__":
    unittest.main()
