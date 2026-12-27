"""Cross-engine matching and provenance checks using synthetic outcomes."""
import unittest

from embodied.validate_transfer import ENGINES, POLICIES, WORLDS, check_rows, summarize


def matrix():
    for label in POLICIES:
        regime, _, seed = label.partition("_s")
        for family, scenario in WORLDS:
            for engine in ENGINES:
                yield {"family": family, "scenario_seed": scenario, "engine": engine,
                       "policy": label, "regime": regime, "training_seed": int(seed) if seed else None,
                       "contacts": 0, "option_calls": 0, "success": False}


class TransferTests(unittest.TestCase):
    def test_equal_success_can_mask_complete_disagreement(self):
        rows = list(matrix())[:4]
        rows[0]["success"] = rows[3]["success"] = True
        result = summarize([rows[0], rows[3], rows[2], rows[1]])
        self.assertEqual(result["fast_success"], result["mujoco_success"])
        self.assertEqual(result["disagreement"], 1)
        self.assertEqual(result["fast_only"], 1)
        self.assertEqual(result["mujoco_only"], 1)

    def test_invalid_pairing(self):
        rows = list(matrix())
        check_rows(rows)
        for invalid in (rows[1:], rows + rows[:1], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                check_rows(invalid)
            with self.assertRaises(ValueError):
                summarize(invalid)

    def test_baseline_cannot_use_options_or_change_seed(self):
        rows = list(matrix())
        for field in ("option_calls", "training_seed"):
            with self.assertRaises(ValueError):
                check_rows([dict(rows[0], **{field: 1}), *rows[1:]])
