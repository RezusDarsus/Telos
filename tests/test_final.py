"""Treatment and reading checks for the final three-arm study."""

from importlib.util import find_spec
import json
from pathlib import Path
import unittest

CHOICE = Path(__file__).resolve().parents[1] / "results/tuning/choice.json"


@unittest.skipUnless(all(find_spec(name) for name in ("gymnasium", "torch", "numpy")),
                     "The final study requires the embodied environment")
class FinalTests(unittest.TestCase):
    @unittest.skipUnless(CHOICE.exists(), "The tuning run is absent")
    def test_settings_match_tuning(self):
        from embodied.final import SETTINGS

        shared = json.loads(CHOICE.read_text(encoding="utf-8"))["shared"]
        self.assertEqual({str(scale): level for scale, level in SETTINGS}, shared)

    def test_seeds_are_fresh(self):
        from embodied import final, matched, mechanism, tuning

        used = {*matched.MAIN_SEEDS, *mechanism.MAIN_SEEDS, *mechanism.DEVELOPMENT_SEEDS,
                *tuning.TUNING_SEEDS, *tuning.DEVELOPMENT_SEEDS}
        self.assertEqual(len(set(final.MAIN_SEEDS)), 400)
        self.assertFalse(used & set(final.MAIN_SEEDS))

    def test_unused_stores_search_but_never_executes(self):
        import torch
        from embodied.final import ARMS
        from embodied.lifetime import LIFETIME
        from embodied.mechanism import primitive_updates
        from embodied.tuning import ScheduledLearner, stage_run

        torch.set_num_threads(1)
        agent = ScheduledLearner(96 + 281, 2)
        stages = [stage_run(agent, ARMS["unused"], 96, i, LIFETIME[i], 1800) for i in range(2)]
        self.assertTrue(all(stage["counts"]["discovery"] for stage in stages))
        self.assertEqual(len(agent.buffer), 2 * 1788)
        self.assertTrue(all(row[1] < 7 and not row[5][7:].any() for row in agent.buffer))
        self.assertEqual(agent.updates, 2 * primitive_updates(2 * 1788))

    def test_readings_follow_the_protocol(self):
        from embodied.final import verdict

        self.assertEqual(verdict(1, 8), "Resolved")
        self.assertEqual(verdict(1, 4), "Resolved and small")
        self.assertEqual(verdict(-2, 4), "Small")
        self.assertEqual(verdict(-2, 6), "Unresolved")

    def test_tuning_arms_are_left_alone(self):
        from embodied import final, tuning

        with self.assertRaises(KeyError):
            final.check({"stages": []}, 600, "missing", 1, 2)
        self.assertEqual(set(tuning.ARMS), {"primitive", "reuse"})


if __name__ == "__main__":
    unittest.main()
