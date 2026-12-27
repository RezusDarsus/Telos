"""Treatment checks for the five-arm mechanism study."""

from importlib.util import find_spec
import json
from pathlib import Path
import unittest

SAVED = Path(__file__).resolve().parents[1] / "results/matched-training/100.json"


@unittest.skipUnless(all(find_spec(name) for name in ("gymnasium", "torch", "numpy")),
                     "The mechanism study requires the embodied environment")
class MechanismTests(unittest.TestCase):
    def stage(self, name):
        import torch
        from embodied.matched import BudgetLearner
        from embodied.mechanism import ARMS, stage_run

        torch.set_num_threads(1)
        agent = BudgetLearner(97 + 281)
        return agent, stage_run(agent, ARMS[name], 97, 0, "warehouse")

    def reproduce(self, name, saved_arm):
        """The two repeated arms must match the earlier study's saved first stage."""
        import torch
        from embodied.matched import BudgetLearner
        from embodied.mechanism import ARMS, stage_run

        torch.set_num_threads(1)
        saved = json.loads(SAVED.read_text(encoding="utf-8"))[saved_arm]["stages"][0]
        current = stage_run(BudgetLearner(100 + 281), ARMS[name], 100, 0, "warehouse")
        self.assertEqual(json.loads(json.dumps(current)), saved)

    @unittest.skipUnless(SAVED.exists(), "The raw matched study is absent")
    def test_primitive_reproduces_matched_study(self):
        self.reproduce("primitive", 1)

    @unittest.skipUnless(SAVED.exists(), "The raw matched study is absent")
    def test_discovery_reproduces_matched_study(self):
        self.reproduce("discovery", 0)

    def test_reuse_stores_every_search_step(self):
        agent, stage = self.stage("reuse")
        searched = stage["counts"]["guard"] + stage["counts"]["discovery"]
        self.assertGreater(searched, 0)
        self.assertEqual(agent.decisions, len(agent.buffer))
        # Navigation decisions may span several steps once a skill has been admitted.
        self.assertGreater(len(agent.buffer), searched)
        if not agent.skills:
            self.assertEqual(len(agent.buffer), 1800 - 12)

    def test_updates_match_primitive_schedule(self):
        from embodied.mechanism import primitive_updates

        self.assertEqual(self.stage("updates")[1]["updates"], self.stage("primitive")[1]["updates"])
        self.assertEqual(primitive_updates(6 * 1788), 2133)

    def test_shadow_pays_for_search_without_executing(self):
        agent, stage = self.stage("shadow")
        self.assertGreater(stage["counts"]["discovery"], 0)
        self.assertTrue(all(row[1] < 7 for row in agent.buffer))
        self.assertEqual(len(agent.buffer), 1800 - 12 - stage["counts"]["guard"] - stage["counts"]["discovery"])

    def test_recorder_tracks_copied_branches(self):
        from copy import deepcopy
        import numpy as np
        from embodied.environment import NavigationEnv
        from embodied.mechanism import recorder

        log, original = [], NavigationEnv.step
        with recorder(log):
            env = NavigationEnv()
            first, _ = env.reset(seed=5)
            branch = deepcopy(env)
            after = env.step(1)[0]
            branch.step(3)
            env.step(1)
        self.assertIs(NavigationEnv.step, original)
        self.assertEqual([row[1] for row in log], [1, 3, 1])
        np.testing.assert_array_equal(log[1][0], first)
        np.testing.assert_array_equal(log[2][0], after)


if __name__ == "__main__":
    unittest.main()
