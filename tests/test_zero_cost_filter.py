from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.zero_cost_filter import (
    FilterLayer, ZeroCostFilter, mask_numbers, unmask_numbers,
)


class ZeroCostFilterTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp_dir.name) / "cache.db"
        self.flt = ZeroCostFilter(game_profile="test_rpg", db_path=self.db_path)

    def tearDown(self) -> None:
        self.flt.close()
        self._tmp_dir.cleanup()

    def test_layer1_regex_press_e_to_interact_under_2ms(self) -> None:
        hit = self.flt.lookup("Press E to interact")
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.layer, FilterLayer.REGEX_TEMPLATE)
        self.assertEqual(hit.translation, "Etkileşime geçmek için [E] tuşuna bas")
        self.assertLess(hit.elapsed_ms, 2.0)

        hold_hit = self.flt.lookup("Hold Space to jump!")
        self.assertIsNotNone(hold_hit)
        assert hold_hit is not None
        self.assertEqual(hold_hit.layer, FilterLayer.REGEX_TEMPLATE)
        self.assertEqual(hold_hit.translation, "Zıplamak için [Boşluk] tuşuna basılı tut!")
        self.assertLess(hold_hit.elapsed_ms, 2.0)

        combo_hit = self.flt.lookup("Press Left Shift to sprint")
        self.assertIsNotNone(combo_hit)
        assert combo_hit is not None
        self.assertEqual(combo_hit.layer, FilterLayer.REGEX_TEMPLATE)
        self.assertEqual(combo_hit.translation, "Depar atmak için [Sol Shift] tuşuna bas")

    def test_layer1_regex_rejects_normal_sentences_that_are_not_keys(self) -> None:
        # "the old lever" is NOT a keyboard/mouse key; must not match L1 REGEX_TEMPLATE
        lever_hit = self.flt.lookup("Press the old lever to open the gate.")
        self.assertIsNotNone(lever_hit)
        assert lever_hit is not None
        self.assertEqual(lever_hit.layer, FilterLayer.EXACT_MASKED)
        self.assertEqual(lever_hit.translation, "Kapıyı açmak için eski kolu çek.")

        # Uncached normal sentences starting with Press/Hold/Use must return None (go to API)
        self.assertIsNone(self.flt.lookup("Press the rusty lever to open the gate."))
        self.assertIsNone(self.flt.lookup("Hold the torch to see in the dark"))
        self.assertIsNone(self.flt.lookup("Use magic to open"))

    def test_layer2_number_masking_you_gained_420_xp_under_2ms(self) -> None:
        masked, nums = mask_numbers("You gained 420 XP")
        self.assertEqual(masked, "You gained <NUM> XP")
        self.assertEqual(nums, ["420"])
        self.assertEqual(unmask_numbers("<NUM> XP kazandın", nums), "420 XP kazandın")

        hit = self.flt.lookup("You gained 420 XP")
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.layer, FilterLayer.EXACT_MASKED)
        self.assertEqual(hit.translation, "420 XP kazandın")
        self.assertLess(hit.elapsed_ms, 2.0)

        hit_multi = self.flt.lookup("Health: 85/120")
        self.assertIsNotNone(hit_multi)
        assert hit_multi is not None
        self.assertEqual(hit_multi.layer, FilterLayer.EXACT_MASKED)
        self.assertEqual(hit_multi.translation, "Can: 85/120")
        self.assertLess(hit_multi.elapsed_ms, 2.0)

    def test_layer3_fuzzy_single_character_ocr_typo_under_2ms(self) -> None:
        # "You galned 420 XP" has a 1-char OCR typo ('i' -> 'l') and dynamic number 420
        hit = self.flt.lookup("You galned 420 XP")
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.layer, FilterLayer.FUZZY_CACHE)
        self.assertGreaterEqual(hit.score, 90.0)
        self.assertEqual(hit.translation, "420 XP kazandın")
        self.assertLess(hit.elapsed_ms, 2.0)

    def test_auto_learning_8_word_limit_and_sqlite_persistence(self) -> None:
        # Short UI notification (5 words <= 8) should be learned and masked automatically
        learned = self.flt.learn("Found 15 iron ore", "15 demir cevheri bulundu")
        self.assertTrue(learned)

        # Long dialogue (11 words > 8) should NOT be auto-cached
        long_learned = self.flt.learn(
            "Now we can finally rest before the long road ahead friend.",
            "Şimdi önümüzdeki uzun yoldan önce nihayet dinlenebiliriz dostum.",
        )
        self.assertFalse(long_learned)

        # Flush background SQLite writer and reload in a fresh instance for the same game profile
        self.flt.close()
        reloaded = ZeroCostFilter(game_profile="test_rpg", db_path=self.db_path)
        try:
            hit = reloaded.lookup("Found 99 iron ore")
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit.layer, FilterLayer.EXACT_MASKED)
            self.assertEqual(hit.translation, "99 demir cevheri bulundu")
            self.assertLess(hit.elapsed_ms, 2.0)

            # Different game profile must have an isolated table
            other_game = ZeroCostFilter(game_profile="other_game", db_path=self.db_path)
            try:
                self.assertIsNone(other_game.lookup("Found 99 iron ore"))
            finally:
                other_game.close()
        finally:
            reloaded.close()

    def test_lru_eviction_caps_cache_size(self) -> None:
        small = ZeroCostFilter(
            game_profile="lru_test",
            db_path=self.db_path,
            max_entries=25,
        )
        try:
            for i in range(40):
                small.learn(f"Itemslot {i} unlocked", f"Yuva {i} açıldı", force=True)
            self.assertLessEqual(small.cache_size, 25)
        finally:
            small.close()


if __name__ == "__main__":
    unittest.main()
