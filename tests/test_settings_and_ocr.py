from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PySide6.QtWidgets import QApplication

from core.capture import Region
from core.ocr import OcrUnavailableError, RapidOcrEngine, create_ocr_engine, is_rapidocr_available
from core.router import build_providers_from_settings
from ui.overlay import OverlayStyle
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


class Phase5SettingsAndOcrTests(unittest.TestCase):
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

    def test_app_settings_and_layout_coexist_in_single_json(self) -> None:
        layout = LayoutSettings(
            monitor=0,
            ocr_region=Region(120, 800, 900, 110),
            overlay_region=Region(120, 680, 900, 110),
            overlay_style=OverlayStyle.OUTLINE,
        )
        save_layout_settings(layout, self.settings_path)

        cfg = AppSettings(
            source_lang="en-US",
            target_lang="tr",
            ocr_engine="winrt",
            color_mode="white",
            overlay_style="outline",
            font_size=24,
            fps=15,
            strategy="bounded_window",
            active_profile="witcher3",
        )
        cfg.providers["nvidia_nim"]["api_key"] = "nvapi-unit-test-dummy"
        save_app_settings(cfg, self.settings_path)

        # Both layout ROI coordinates and app settings must remain intact
        reloaded_cfg = load_app_settings(self.settings_path)
        reloaded_layout = load_layout_settings(self.settings_path)
        self.assertEqual(reloaded_cfg.font_size, 24)
        self.assertEqual(reloaded_cfg.fps, 15)
        self.assertEqual(reloaded_cfg.strategy, "bounded_window")
        self.assertEqual(reloaded_cfg.active_profile, "witcher3")
        self.assertEqual(reloaded_cfg.providers["nvidia_nim"]["api_key"], "nvapi-unit-test-dummy")
        self.assertEqual(reloaded_layout.ocr_region, Region(120, 800, 900, 110))
        self.assertEqual(reloaded_layout.overlay_region, Region(120, 680, 900, 110))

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

    def test_settings_window_and_tray_instantiate_and_save(self) -> None:
        initial = AppSettings()
        win = SettingsWindow(
            settings=initial,
            settings_path=self.settings_path,
            profiles_dir=self.profiles_dir,
        )
        tray = SystemTrayController()
        saved_events: list[AppSettings] = []
        win.settings_saved.connect(saved_events.append)

        win._font_spin.setValue(26)
        win._glossary_editor.setPlainText(json.dumps({"Witcher": "Efsunger"}))
        win._on_save_clicked()

        self.assertEqual(len(saved_events), 1)
        self.assertEqual(saved_events[0].font_size, 26)
        self.assertEqual(
            load_profile_glossary_dict("default", self.profiles_dir),
            {"Witcher": "Efsunger"},
        )
        tray.close()
        win.close()


if __name__ == "__main__":
    unittest.main()
