import unittest

from core.debounce import (
    DebounceConfig, DebounceState, LineInterrupted, ScreenCleared, SegmentReady, SubtitleDebouncer,
    split_sentences,
)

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
        events, now = type_text(d, "Press the old lever to open the gate")
        self.assertEqual(segments(events), [])
        events, _ = idle(d, now, 1.0)
        self.assertEqual(segments(events), ["Press the old lever to open the gate"])
        self.assertIs(d.state, DebounceState.STABLE)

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


if __name__ == "__main__":
    unittest.main()
