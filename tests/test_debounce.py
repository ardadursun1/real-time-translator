import json
import sys
import tempfile
import unittest
from pathlib import Path

from PySide6.QtWidgets import QApplication

from core.debounce import (
    DebounceConfig,
    DebounceState,
    LineInterrupted,
    ScreenCleared,
    SegmentReady,
    SubtitleDebouncer,
    SubtitleMode,
    split_sentences,
)
from core.i18n import set_language
from main import _apply_cli_overrides, parse_args
from ui.settings_window import AppSettings, SettingsWindow, load_app_settings

FRAME_S = 0.08  # ~12 fps


def type_text(debouncer, text, start=0.0, char_s=0.04):
    events, now = [], start
    for i in range(1, len(text) + 1):
        events += debouncer.update(text[:i], now)
        now += char_s
    return events, now


def idle(debouncer, start, duration, text=None):
    events, now = [], start
    while now < start + duration:
        events += debouncer.update(text, now) if text is not None else debouncer.tick(now)
        now += FRAME_S
    return events, now


def segments(events):
    return [e.text for e in events if isinstance(e, SegmentReady)]


class DebounceTests(unittest.TestCase):
    def test_typewriter_line_emits_single_clean_output(self):
        d = SubtitleDebouncer()
        self.assertIs(d.mode, SubtitleMode.GAME)
        events, now = type_text(d, "Press the old lever to open the gate")
        self.assertEqual(segments(events), [])
        events, _ = idle(d, now, 1.0)
        self.assertEqual(segments(events), ["Press the old lever to open the gate"])
        self.assertIs(d.state, DebounceState.STABLE)

    def test_game_mode_holds_progressive_hello_world_until_stable(self):
        d = SubtitleDebouncer(DebounceConfig(mode=SubtitleMode.GAME))
        self.assertEqual(d.update("Hello", 0.00), [])
        self.assertEqual(d.update("Hello wor", 0.08), [])
        self.assertEqual(d.update("Hello world.", 0.16), [])
        # Not yet past 200ms stability window from 0.16
        self.assertEqual(d.tick(0.28), [])
        # Stabilizes after 200ms without emitting partial prefixes
        committed = d.tick(0.37)
        self.assertEqual(segments(committed), ["Hello world."])

    def test_ocr_flicker_after_commit_does_not_reemit(self):
        d = SubtitleDebouncer()
        _, now = type_text(d, "Where did the merchant go?")
        events, now = idle(d, now, 0.5)
        self.assertEqual(len(segments(events)), 1)
        for noisy in ("Where did the rnerchant go?", "Where did the merchant go", "Where did the merchant go?"):
            events = d.update(noisy, now)
            now += FRAME_S
            events += idle(d, now, 0.5)[0]
            self.assertEqual(segments(events), [])

    def test_early_sentence_rule_splits_without_duplicates(self):
        d = SubtitleDebouncer()
        text = "You made it. Now we can finally rest."
        events, now = type_text(d, text)
        early = [e for e in events if isinstance(e, SegmentReady)]
        self.assertEqual([e.text for e in early], ["You made it."])
        self.assertTrue(early[0].early)
        events, _ = idle(d, now, 0.5)
        self.assertEqual(segments(events), ["Now we can finally rest."])

    def test_early_commit_can_be_disabled(self):
        d = SubtitleDebouncer(DebounceConfig(early_commit=False))
        events, now = type_text(d, "You made it. Now we can finally rest.")
        events += idle(d, now, 0.5)[0]
        self.assertEqual(segments(events), ["You made it. Now we can finally rest."])

    def test_instant_multi_sentence_subtitle_is_one_output(self):
        d = SubtitleDebouncer()
        text = "Stay close. The woods are dangerous at night."
        events, _ = idle(d, 0.0, 0.6, text=text)
        self.assertEqual(segments(events), [text])

    def test_unrelated_text_interrupts_previous_line(self):
        d = SubtitleDebouncer()
        _, now = type_text(d, "The bridge is out, we need another way")
        _, now = idle(d, now, 0.4)
        events = d.update("Quick! Grab the torch!", now)
        self.assertEqual([type(e) for e in events], [LineInterrupted])
        events, _ = idle(d, now, 0.5)
        self.assertEqual(segments(events), ["Quick! Grab the torch!"])

    def test_short_blank_within_grace_period_is_ignored(self):
        d = SubtitleDebouncer()
        _, now = type_text(d, "Hold on")
        _, now = idle(d, now, 0.4)
        events, now = idle(d, now, 0.2, text="")
        events += idle(d, now, 0.4, text="Hold on")[0]
        self.assertEqual(events, [])

    def test_blank_beyond_grace_period_clears_screen(self):
        d = SubtitleDebouncer()
        _, now = type_text(d, "Hold on")
        _, now = idle(d, now, 0.4)
        events, now = idle(d, now, 0.5, text="")
        self.assertEqual([type(e) for e in events], [ScreenCleared])
        self.assertIs(d.state, DebounceState.IDLE)
        events, _ = idle(d, now, 0.5, text="Hold on")
        self.assertEqual(segments(events), ["Hold on"])

    def test_split_sentences_keeps_abbreviations(self):
        self.assertEqual(split_sentences("Mr. Smith left. Did he?"), ["Mr. Smith left.", "Did he?"])

    def test_video_mode_fast_cuts_on_second_frame_and_rejects_single_frame_flicker(self):
        d = SubtitleDebouncer(DebounceConfig(mode=SubtitleMode.VIDEO))

        # 1) Single-frame OCR noise while idle -> immediately wiped on next blank frame
        self.assertEqual(d.update("Random 1-frame artifact", 0.00), [])
        self.assertEqual(d.update("", 0.05), [])

        # 2) Line A appears and is confirmed on the 2nd consecutive frame (50ms -> immediate emit!)
        self.assertEqual(d.update("Line A: We must protect the city!", 0.10), [])
        ev_a = d.update("Line A: We must protect the city!", 0.15)
        self.assertEqual(segments(ev_a), ["Line A: We must protect the city!"])
        self.assertIs(d.state, DebounceState.STABLE)

        # 3) Single-frame OCR glitch while Line A is active -> ignored when Line A returns next frame
        self.assertEqual(d.update("Corrupted 1-frame flash", 0.40), [])
        self.assertEqual(d.update("Line A: We must protect the city!", 0.45), [])

        # 4) Instant cut to Line B (even with shared prefix/words!) -> interrupts & emits on 2nd frame
        self.assertEqual(d.update("Line B: We must leave the castle!", 1.00), [])
        ev_b = d.update("Line B: We must leave the castle!", 1.05)
        self.assertEqual([type(e) for e in ev_b], [LineInterrupted, SegmentReady])
        self.assertEqual(segments(ev_b), ["Line B: We must leave the castle!"])

        # 5) Static letterbox confirmation via tick() (~95ms) without second OCR call
        self.assertEqual(d.update("Line C on static black bar", 2.00), [])
        self.assertEqual(d.tick(2.05), [])
        ev_c = d.tick(2.10)
        self.assertEqual(segments(ev_c), ["Line C on static black bar"])

        # 6) Fast overlay clearance when subtitle disappears (2 blank frames / ~80ms)
        self.assertEqual(d.update("", 3.00), [])
        ev_clear = d.update("", 3.08)
        self.assertEqual([type(e) for e in ev_clear], [ScreenCleared])
        self.assertIs(d.state, DebounceState.IDLE)

    def test_live_mode_switch_cli_override_and_legacy_config_compatibility(self):
        app = QApplication.instance() or QApplication(sys.argv[:1])
        self.assertIsNotNone(app)

        # 1) Live runtime hot-switch between game and video modes
        d = SubtitleDebouncer(DebounceConfig(mode=SubtitleMode.GAME))
        d.update("Grow", 0.00)
        d.update("Growing", 0.05)
        self.assertEqual(d.state, DebounceState.TYPING)

        d.set_mode(SubtitleMode.VIDEO)
        self.assertIs(d.mode, SubtitleMode.VIDEO)
        self.assertIs(d.state, DebounceState.IDLE)
        self.assertEqual(d.update("Instant movie caption", 1.00), [])
        self.assertEqual(segments(d.update("Instant movie caption", 1.05)), ["Instant movie caption"])

        # 2) CLI --mode video override
        parsed = parse_args(["--mode", "video"])
        cfg = AppSettings()
        self.assertEqual(cfg.subtitle_mode, "game")
        self.assertTrue(_apply_cli_overrides(cfg, parsed))
        self.assertEqual(cfg.subtitle_mode, "video")

        # 3) Legacy user_settings.json missing subtitle_mode defaults to 'game', and UI saves 'video'
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            settings_path = base / "user_settings.json"
            profiles_dir = base / "profiles"
            settings_path.write_text(json.dumps({"ui_language": "en", "fps": 12}), encoding="utf-8")

            loaded = load_app_settings(settings_path)
            self.assertEqual(loaded.subtitle_mode, "game")

            set_language("en")
            win = SettingsWindow(
                settings=loaded,
                settings_path=settings_path,
                profiles_dir=profiles_dir,
            )
            try:
                idx_game = win._subtitle_mode_combo.findData("game")
                idx_video = win._subtitle_mode_combo.findData("video")
                self.assertEqual(
                    win._subtitle_mode_combo.itemText(idx_game),
                    "Game / Typewriter (Wait for progressive text)",
                )
                self.assertEqual(
                    win._subtitle_mode_combo.itemText(idx_video),
                    "Video / Movie (Instant subtitles — fast cut)",
                )

                set_language("tr")
                self.assertEqual(
                    win._subtitle_mode_combo.itemText(idx_game),
                    "Oyun / Daktilo (Harf harf yazılan metni bekler)",
                )
                self.assertEqual(
                    win._subtitle_mode_combo.itemText(idx_video),
                    "Video / Film (Anlık altyazı — hızlı geçiş)",
                )

                win._subtitle_mode_combo.setCurrentIndex(idx_video)
                win._on_save_clicked()

                reloaded = load_app_settings(settings_path)
                self.assertEqual(reloaded.subtitle_mode, "video")
            finally:
                win.force_close()
                set_language("auto")


if __name__ == "__main__":
    unittest.main()
