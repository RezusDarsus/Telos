"""Accounting and pairing checks for the matched-budget study."""

from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
import unittest


@unittest.skipUnless(all(find_spec(name) for name in ("gymnasium", "torch", "numpy")),
                     "The matched study requires the embodied environment")
class MatchedTrainingTests(unittest.TestCase):
    def test_count_copied_branches_and_restore_environment(self):
        from embodied.matched import Exhausted, NavigationEnv, meter

        original = NavigationEnv.step
        counts = {}
        env = NavigationEnv()
        env.reset(seed=112)
        with meter(counts, "discovery", 2):
            env.step(1)
            deepcopy(env).step(1)
            with self.assertRaises(Exhausted):
                env.step(1)
        self.assertIs(original, NavigationEnv.step)
        self.assertEqual(counts["discovery"], 2)

    def test_boundary_truncates_episode(self):
        from embodied.matched import NavigationEnv, meter

        with meter({}, "train", 1, truncate=True):
            env = NavigationEnv()
            env.reset(seed=117)
            _, _, _, truncated, _ = env.step(0)
            self.assertTrue(truncated)

    def test_pair_checks(self):
        from embodied.matched import summarize

        sample = Path(__file__).resolve().parents[1] / "results/matched-training/100.json"
        if not sample.exists():
            self.skipTest("The compact package omits the raw study")
        pair = json.loads(sample.read_text(encoding="utf-8"))
        self.assertEqual(summarize(100, pair)["lifelong_steps"], 10800)
        for mutate in ("scenario_seed", "option_calls"):
            corrupt = deepcopy(pair)
            corrupt[0]["tests"]["masked"][0][mutate] += 1
            with self.assertRaises(ValueError):
                summarize(100, corrupt)
        pair[1]["stages"][1]["counts"]["train_to_900"] -= 1
        with self.assertRaises(ValueError):
            summarize(100, pair)

    def test_bootstrap_requires_full_sample(self):
        from embodied.matched import interval

        with self.assertRaises(ValueError):
            interval([1.0] * 45)
        self.assertEqual(tuple(interval([-7.0] * 46)), (-7.0, -7.0))
