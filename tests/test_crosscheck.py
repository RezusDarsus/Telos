"""Policy restoration and engine checks for the MuJoCo comparison."""

from importlib.util import find_spec
import json
from pathlib import Path
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "results/final-dev"


@unittest.skipUnless(all(find_spec(name) for name in ("gymnasium", "torch", "numpy", "mujoco")),
                     "The comparison requires the embodied environment and MuJoCo")
class CrosscheckTests(unittest.TestCase):
    def test_maps_are_unused_by_the_final_study(self):
        from embodied.crosscheck import maps_for
        from embodied.lifetime import SPLITS, seeds_for

        for role in SPLITS:
            if role != "family-test":
                used = seeds_for(600, "warehouse", role, 5400)
                self.assertFalse(set(maps_for(600)) & set(used))

    @unittest.skipUnless(SOURCE.exists(), "Development checkpoints are absent")
    def test_restored_policy_repeats_its_saved_evaluation(self):
        from embodied.crosscheck import restore
        from embodied.lifetime import evaluate, seeds_for

        saved = json.loads((SOURCE / "96_reuse_1x_2u.json").read_text(encoding="utf-8"))["tests"][:8]
        agent, hint = restore(SOURCE, 96, "reuse_1x_2u")
        rows = evaluate(agent, "warehouse", seeds_for(96, "warehouse", "test", 8), hint)
        self.assertEqual([{k: row[k] for k in saved[0]} for row in rows], saved)

    def test_episodes_really_use_mujoco(self):
        from embodied import learning
        from embodied.crosscheck import maps_for
        from embodied.physics import PhysicsEnv

        agent, original, steps = learning.Learner(0), PhysicsEnv.step, []

        def counted(env, action):
            steps.append(action)
            return original(env, action)

        with patch.object(learning, "NavigationEnv", PhysicsEnv), patch.object(PhysicsEnv, "step", counted):
            row = agent.episode("warehouse", maps_for(96)[0], 0.75, primitives_only=True)
        self.assertEqual(len(steps), row["steps"])
        self.assertIsNot(learning.NavigationEnv, PhysicsEnv)


if __name__ == "__main__":
    unittest.main()
