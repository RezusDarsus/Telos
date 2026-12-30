"""Treatment, seed and reading checks for the study of given forward repeats."""

from importlib.util import find_spec
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(all(find_spec(name) for name in ("gymnasium", "torch", "numpy", "mujoco")),
                     "The study requires the embodied environment and MuJoCo")
class RepeatTests(unittest.TestCase):
    def test_given_skills_are_forward_repeats_that_may_start_anywhere(self):
        import numpy as np
        from embodied.environment import CONTROLS, FEATURES
        from embodied.repeat import FORWARD, GIVEN, GivenLearner

        self.assertEqual(CONTROLS[FORWARD], (1.0, 0.0))
        self.assertEqual([s.actions for s in GIVEN], [(FORWARD,) * 3, (FORWARD,) * 5])
        for obs in (np.zeros(len(FEATURES), np.float32), np.full(len(FEATURES), 9, np.float32)):
            self.assertEqual(np.flatnonzero(GivenLearner(0, 1).mask(obs)).tolist(), list(range(9)))

    def test_given_learner_trains_like_the_others_and_uses_its_skills(self):
        import torch
        from embodied.lifetime import LIFETIME
        from embodied.mechanism import primitive_updates
        from embodied.repeat import ARMS, GIVEN, GivenLearner
        from embodied.tuning import stage_run

        torch.set_num_threads(1)
        agent = GivenLearner(96 + 281, 2)
        stages = [stage_run(agent, ARMS["given"], 96, i, LIFETIME[i], 1800) for i in range(2)]
        self.assertEqual(agent.updates, 2 * primitive_updates(2 * 1788))
        self.assertTrue(all("discovery" not in s["counts"] and sum(s["counts"].values()) == 1800 for s in stages))
        self.assertEqual({row[1] for row in agent.buffer if row[1] >= 7}, {7, 8})
        self.assertTrue(all(row[5][7:9].all() and not row[5][9:].any() for row in agent.buffer))
        self.assertEqual((tuple(agent.skills), agent.blocked), (GIVEN, set()))
        # A finished three-command skill is discounted as three steps.
        self.assertTrue(any(row[1] == 7 and abs(row[4] - .98 ** 3) < 1e-9 for row in agent.buffer))

    def test_seeds_and_maps_are_new(self):
        from embodied import final, matched, mechanism, repeat, tuning
        from embodied.lifetime import seeds_for

        used = {*matched.MAIN_SEEDS, *mechanism.MAIN_SEEDS, *mechanism.DEVELOPMENT_SEEDS, *tuning.TUNING_SEEDS,
                *tuning.DEVELOPMENT_SEEDS, *final.MAIN_SEEDS}
        self.assertEqual(len(set(repeat.MAIN_SEEDS)), 400)
        self.assertFalse(used & set(repeat.MAIN_SEEDS))
        tests = {m for s in (*used, *repeat.MAIN_SEEDS) for m in repeat.maps_for(s)}
        self.assertEqual(len(tests), 50 * (len(used) + 400))
        training = {m for s in repeat.MAIN_SEEDS for f in repeat.LIFETIME for r in ("train", "select", "validate", "guard")
                    for i in range(6) for m in seeds_for(s, f, r, 400, i)}
        self.assertFalse(training & tests)

    def test_readings_follow_the_protocol(self):
        from embodied.repeat import reading, repeated

        self.assertEqual(reading(-4, -1), "Discovery is worth more than given repeats")
        self.assertEqual(reading(1, 8), "Given repeats are worth more than discovery")
        self.assertEqual(reading(-2, 4), "No more than a small difference")
        self.assertEqual(reading(-6, 1), "Unresolved")
        self.assertTrue(repeated("mujoco", -9, -1) and repeated("fast", -4, 2))
        self.assertFalse(repeated("mujoco", -9, 1) or repeated("fast", -6, 2))

    def test_other_studies_are_left_alone(self):
        from embodied import repeat, tuning

        self.assertEqual(set(tuning.ARMS), {"primitive", "reuse"})
        self.assertIsNot(tuning.ScheduledLearner, repeat.GivenLearner)


if __name__ == "__main__":
    unittest.main()
