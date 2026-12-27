"""Regression checks for the two frozen, recorded-study figures."""

import unittest

from research.figures import RESULTS, engine_summary, grid_summary, insert, matched_summary, number, warehouse_summary


class RecordedFigures(unittest.TestCase):
    def test_pairing_and_grid_intervals(self):
        rows, groups = grid_summary()
        self.assertEqual(len(groups["E"]), 48)
        self.assertEqual([row["comparator_goals"] for row in rows], [250, 253, 297, 429, 476])
        self.assertEqual({row["full_goals"] for row in rows}, {357})
        for row, expected in [(rows[0], ["+8.9", "+5.3", "+12.6"]),
                              (rows[-1], ["−9.9", "−13.7", "−6.1"])]:
            keys = ("full_minus_comparator_pp", "low_pp", "high_pp")
            self.assertEqual([number(row[k], True) for k in keys], expected)

    def test_warehouse_raw_pairs(self):
        rows = warehouse_summary()
        self.assertEqual([row["lifelong_minus_primitive_pp"] for row in rows], [20, -20, 0, -30, -40])
        names = ["lifelong", "primitive", "reset", "frozen-prior"]
        self.assertEqual([sum(row[key] for row in rows) for key in names], [19, 26, 7, 19])

    def test_reject_duplicate_and_invalid_probabilities(self):
        with self.assertRaises(ValueError):
            insert({20: 0.8}, 20, 0.9)
        with self.assertRaises(ValueError):
            insert({}, 20, float("nan"))

    def test_engine_pairs(self):
        engines = engine_summary()
        self.assertEqual([row["fast_only"] + row["mujoco_only"] for row in engines], [43, 31, 3])
        self.assertEqual(sum(row["pairs"] for row in engines), 275)
        for row in engines:
            self.assertEqual(sum(row[k] for k in ("both", "neither", "fast_only", "mujoco_only")), row["pairs"])

    def test_complete_matched_training(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is required to reproduce the matched interval.")
        rows, estimate, low, high = matched_summary(RESULTS / "matched-training")
        self.assertEqual([r["seed"] for r in rows], list(range(100, 146)))
        self.assertEqual([round(x, 1) for x in (estimate, low, high)], [-16.1, -23.9, -8.3])
