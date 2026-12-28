"""Reading corrections, record checks and the decision table of the retest."""

from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "results/final-dev"


@unittest.skipUnless(all(find_spec(name) for name in ("gymnasium", "torch", "numpy", "mujoco")),
                     "The retest requires the embodied environment and MuJoCo")
class RetestTests(unittest.TestCase):
    def reading(self, engine, hint):
        env = engine("warehouse")
        first, _ = env.reset(seed=5, options={"mobility_hint": hint})
        from embodied.retest import HINT
        return float(first[HINT]), float(env.step(1)[0][HINT]), first

    def test_cap_applies_only_where_the_protocol_says(self):
        from embodied.physics import PhysicsEnv
        from embodied.retest import UncappedEnv

        self.assertEqual(self.reading(PhysicsEnv, 3.4)[:2], (1.0, 1.0))
        for value in self.reading(UncappedEnv, 3.4)[:2]:
            self.assertAlmostEqual(value, 1.7, places=5)
        # Below the cap the two engines must give identical observations.
        self.assertTrue((self.reading(PhysicsEnv, 1.5)[2] == self.reading(UncappedEnv, 1.5)[2]).all())

    @unittest.skipUnless(SOURCE.exists(), "Development checkpoints are absent")
    def test_reading_is_remeasured_in_mujoco(self):
        from embodied.crosscheck import restore
        from embodied.environment import NavigationEnv
        from embodied.physics import PhysicsEnv
        from embodied.retest import measured_hint

        stored = restore(SOURCE, 96, "primitive_1x_2u")[1]
        self.assertEqual(measured_hint(96, NavigationEnv), stored)
        self.assertGreater(measured_hint(96, PhysicsEnv), 1.5 * stored)

    @unittest.skipUnless(SOURCE.exists(), "Development checkpoints are absent")
    def test_conditions_reach_the_policy(self):
        from embodied import retest

        seen = {}

        def record(agent, family, maps, hint, *, primitive_only=False):
            seen.setdefault(condition, []).append((retest.learning.NavigationEnv, round(hint, 3), primitive_only))
            return []

        with patch.object(retest, "evaluate", record):
            for condition in (*retest.CONDITIONS, *retest.ORIGINAL):
                retest.test_cells(96, SOURCE, condition)
        self.assertEqual({k: v[0][0].__name__ for k, v in seen.items()},
                         {"corrected": "PhysicsEnv", "swapped": "NavigationEnv", "uncapped": "UncappedEnv",
                          "original_fast": "NavigationEnv", "original_mujoco": "PhysicsEnv"})
        self.assertTrue(all(len(v) == 8 and sum(not off for *_, off in v) == 2 for v in seen.values()))
        self.assertEqual(seen["corrected"][0][1], seen["swapped"][0][1])
        self.assertLess(seen["original_mujoco"][0][1], seen["corrected"][0][1])

    def test_decision_table(self):
        from embodied.retest import explanation

        self.assertEqual(explanation((-3, 1), (2, 6)), "Accounts for the loss")
        self.assertEqual(explanation((-6, -1), (2, 6)), "Accounts for part of the loss")
        self.assertEqual(explanation((-6, -1), (-1, 6)), "No support")
        self.assertIn("at most small", explanation((-6, -1), (-1, 2)))
        self.assertIn("at most small", explanation((-9, -4), (-4, -1)))


if __name__ == "__main__":
    unittest.main()
