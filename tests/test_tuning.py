"""Schedule, storage and selection checks for the tuning study."""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

SAVED = Path(__file__).resolve().parents[1] / "results/mechanism/200_primitive.json"


@unittest.skipUnless(all(find_spec(name) for name in ("gymnasium", "torch", "numpy")),
                     "The tuning study requires the embodied environment")
class TuningTests(unittest.TestCase):
    def stages(self, name, level, seed=96, count=1, budget=1800):
        import torch
        from embodied.lifetime import LIFETIME
        from embodied.tuning import ARMS, ScheduledLearner, stage_run

        torch.set_num_threads(1)
        agent = ScheduledLearner(seed + 281, level)
        return agent, [stage_run(agent, ARMS[name], seed, i, LIFETIME[i], budget) for i in range(count)]

    @unittest.skipUnless(SAVED.exists(), "The raw five-arm study is absent")
    def test_level_one_reproduces_five_arm_primitive(self):
        saved = json.loads(SAVED.read_text(encoding="utf-8"))["stages"][:2]
        self.assertEqual(json.loads(json.dumps(self.stages("primitive", 1, seed=200, count=2)[1])), saved)

    def test_learners_share_one_update_schedule(self):
        from embodied.mechanism import primitive_updates

        for level in (1, 4):
            for name in ("primitive", "reuse"):
                agent, stages = self.stages(name, level, count=2)
                self.assertEqual([s["updates"] for s in stages],
                                 [level * primitive_updates(1788),
                                  level * (primitive_updates(2 * 1788) - primitive_updates(1788))])

    def test_search_steps_enter_replay(self):
        agent, (stage,) = self.stages("reuse", 1)
        searched = stage["counts"]["guard"] + stage["counts"]["discovery"]
        self.assertGreater(searched, 0)
        # Decisions count navigation only; one decision may span several steps after a skill is admitted.
        self.assertEqual(len(agent.buffer), agent.decisions + searched)

    def test_larger_budget_keeps_every_transition(self):
        agent, (stage,) = self.stages("primitive", 1, budget=5400)
        self.assertEqual(sum(stage["counts"].values()), 5400)
        self.assertEqual(len(agent.buffer), 5388)
        self.assertGreaterEqual(agent.buffer.maxlen, 6 * 5388)

    def test_choice_averages_learners_and_prefers_fewer_updates(self):
        from embodied.tuning import ARMS, LEVELS, SCALES, choose

        rates = {(n, s, u): 0.0 for n in ARMS for s in SCALES for u in LEVELS}
        rates["primitive", 1, 8] = 50.0
        rates["primitive", 1, 4] = rates["reuse", 1, 4] = 30.0
        self.assertEqual(choose(rates), {1: 4, 3: 1})

    def test_resume_refuses_a_different_run(self):
        from embodied.tuning import prepare

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run"
            prepare(path, {"seeds": (1, 2)})
            prepare(path, {"seeds": (1, 2)})
            with self.assertRaises(ValueError):
                prepare(path, {"seeds": (1, 3)})


if __name__ == "__main__":
    unittest.main()
