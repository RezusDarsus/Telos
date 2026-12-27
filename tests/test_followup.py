"""Lightweight checks of the paired deployment analysis."""

import unittest

from embodied.followup import ARMS, SEEDS, maps, paired_interval, summarize


class FrozenFollowupTests(unittest.TestCase):
    def rows(self):
        return [{"training_seed": 20, "scenario_seed": scenario, "arm": arm,
                 "success": int(arm == "enabled" and scenario % 2 == 0),
                 "contacts": 0, "steps": 2, "option_calls": int(arm == "enabled"),
                 "goal_distance": 1.5}
                for arm in ARMS for scenario in maps(20)]

    def test_paired_maps_and_contrast(self):
        self.assertEqual(len({i for s in SEEDS for i in maps(s)}), 500)
        row = summarize(20, self.rows()[::-1])
        self.assertEqual(row["enabled_minus_masked_pp"], 50.0)
        self.assertEqual(row["wins_vs_primitive"], 50)
        self.assertEqual(row["losses_vs_primitive"], 0)

    def test_incomplete_duplicate_or_unmasked_records_fail(self):
        rows = self.rows()
        with self.assertRaises(ValueError):
            summarize(20, rows[1:])
        with self.assertRaises(ValueError):
            summarize(20, rows + rows[:1])
        rows[-1]["option_calls"] = 1
        with self.assertRaises(ValueError):
            summarize(20, rows)

    def test_paired_interval(self):
        self.assertEqual(paired_interval([10] * 5), (10, 10))
        self.assertEqual(paired_interval([0, 0, 0, 0, 100]), (0, 60))
        with self.assertRaises(ValueError):
            paired_interval([0] * 4)
