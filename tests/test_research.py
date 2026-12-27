"""Invariant checks for the simulator and research pipeline."""

import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from robotics.experiment import GENERATIONS, run, run_episode, scenarios
from robotics.gemini import MODEL, propose, validate_proposal
from robotics.knowledge import Memory, initial_memory, score_beliefs
from robotics.learning import Agent, Skill, breed, priority
from robotics.twin import ACTIONS, Navigation, Scenario, World


def sample_world(walls=(), tracks=(), goal=(3, 1), context="normal"):
    return World(Scenario(0, "scatter", context, 4), frozenset(walls), {}, tuple(tracks), (1, 1), goal)


class ShieldTests(unittest.TestCase):
    def test_wall_intervention(self):
        nav = Navigation(sample_world(walls=[(2, 1)]))
        result = nav.step("forward")
        self.assertTrue(result.intervention)
        self.assertFalse(result.collision)
        self.assertEqual(nav.point, (1, 1))

    def test_incoming_hazard_forbids_target_even_when_prediction_misses(self):
        nav = Navigation(sample_world(tracks=[((2, 2), (2, 1))]))
        self.assertNotIn((2, 1), nav.forecast)
        self.assertNotIn("forward", nav.safe_actions())
        self.assertTrue(nav.step("forward").intervention)

    def test_no_available_action_terminates(self):
        nav = Navigation(sample_world(walls=[(0, 1), (2, 1)], tracks=[((1, 2), (1, 1))]))
        result = nav.step("stop")
        self.assertEqual(nav.tick, 0)
        self.assertTrue(nav.done and result.intervention)
        with self.assertRaises(ValueError):
            nav.step("forward")

    def test_battery_budget_cannot_be_overdrawn(self):
        nav = Navigation(sample_world())
        nav.battery = 0.12
        self.assertEqual(nav.safe_actions(), ("stop",))
        nav.step("forward")
        self.assertGreaterEqual(nav.battery, 0)
        self.assertTrue(nav.done)

    def test_adaptive_weights_do_not_change_allowed_actions(self):
        nav = Navigation(sample_world(context="crowded"))
        actions = nav.safe_actions()
        self.assertGreater(priority(nav, True).caution, priority(nav, False).caution)
        self.assertEqual(nav.safe_actions(), actions)


class KnowledgeTests(unittest.TestCase):
    def test_exact_corruption_rates_and_recovery(self):
        for prior in ("none", "0", "30", "50", "70", "100"):
            with self.subTest(prior=prior):
                memory = initial_memory(prior, 8)
                expected = 0 if prior == "none" else int(prior) // 10
                self.assertEqual(score_beliefs(memory)["wrong_priors"], expected)
                for index in range(20):
                    material = memory.choose_experiment(Random(index), True)
                    memory.run_experiment(material, index, 1)
                result = score_beliefs(memory)
                self.assertEqual(result["belief_accuracy"], 1)
                if expected:
                    self.assertEqual(result["correction_recall"], 1)
                if prior not in ("none", "100"):
                    self.assertEqual(result["correct_prior_retention"], 1)

    def test_active_selection_uses_exposure(self):
        memory = initial_memory("50", 0)
        memory.beliefs[5].exposure = 200
        self.assertEqual(memory.choose_experiment(Random(1), True), 5)

    def test_withheld_probe_runs_same_twin_but_keeps_supplied_belief(self):
        updated = initial_memory("100", 0)
        fixed = initial_memory("100", 0)
        for seed in (5, 6):
            updated.run_experiment(0, seed, 1)
            fixed.run_experiment(0, seed, 1, learn=False)
        fields = ("material", "treatment_energy", "control_energy", "twin_episodes", "primitive_steps")
        self.assertEqual([[row[field] for field in fields] for row in updated.experiments],
                         [[row[field] for field in fields] for row in fixed.experiments])
        self.assertTrue(all(row["evidence_withheld"] for row in fixed.experiments))
        self.assertEqual(updated.beliefs[0].sign, -1)
        self.assertEqual(fixed.beliefs[0].sign, 1)

    def test_memory_round_trip(self):
        memory = initial_memory("100", 0)
        memory.run_experiment(0, 0, 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "memory.json"
            memory.save(path)
            self.assertEqual(Memory.load(path), memory)


class BenchmarkTests(unittest.TestCase):
    def test_frozen_tests_and_disjoint_seeds(self):
        evaluation = {scenario.seed for split in ("retention", "shift", "unseen")
                      for scenario in scenarios(9, 1, split, 25)}
        self.assertEqual(len(evaluation), 75)
        for generation in range(1, GENERATIONS + 1):
            for split in ("retention", "shift", "unseen"):
                self.assertEqual(scenarios(9, generation, split, 25), scenarios(9, 1, split, 25))
            for split in ("train", "selection", "validation"):
                self.assertTrue(evaluation.isdisjoint(s.seed for s in scenarios(9, generation, split, 25)))

    def test_breeding_can_compose_bounded_parent_phases(self):
        source = Skill("ancestor", (((1.0,) * 7, 3),))
        descendant = breed(Random(5), "descendant", [source], True)
        self.assertEqual(len(descendant.phases), 2)
        self.assertEqual(descendant.parents, ("ancestor", "ancestor"))
        for weights, duration in descendant.phases:
            self.assertTrue(all(-3 <= weight <= 4 for weight in weights))
            self.assertTrue(2 <= duration <= 5)

    def test_episode_budget_and_replay(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run"
            summary = run(0, "E", "50", 24, 5, path)
            self.assertEqual(summary["train_episodes"], GENERATIONS * 24)
            memory = Memory.load(path / "memory.json")
            with (path / "episodes.jsonl").open(encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle]
            local = [r for r in rows if r["split"] not in ("retention", "shift", "unseen")]
            self.assertEqual(len(local) + sum(r["twin_episodes"] for r in memory.experiments), summary["train_episodes"])
            self.assertEqual(sum(r["steps"] for r in local) + sum(r["primitive_steps"] for r in memory.experiments),
                             summary["train_steps"])
            agent = Agent.load(path / "policy.json", memory, Random(1))
            demo = json.loads((path / "demo.json").read_text(encoding="utf-8"))
            previous_values = agent.values.copy()
            replay = run_episode(agent, Scenario(**demo["scenario"]))
            self.assertEqual([list(row) for row in replay["trace"]], demo["trace"])
            self.assertEqual(replay["success"], demo["success"])
            self.assertEqual(replay["collisions"], 0)
            self.assertEqual(agent.values, previous_values)
            self.assertTrue(all(event[2] in ACTIONS for event in replay["trace"]))


class GeminiTests(unittest.TestCase):
    def test_rejects_executable_or_out_of_range_proposals(self):
        examples = [
            {"hypothesis": "", "phases": [{"weights": [1] * 7, "duration": 99}]},
            {"hypothesis": "", "phases": [{"weights": [True] * 7, "duration": 2}]},
            {"hypothesis": "", "phases": [{"weights": [float("nan")] * 7, "duration": 2}]},
            {"hypothesis": "", "phases": ["move forward"]},
        ]
        for bad in examples:
            with self.assertRaises(ValueError):
                validate_proposal(bad, "invalid")

    def test_api_contract_with_mocked_transport(self):
        proposal = {"hypothesis": "Use proximity costs", "phases": [{"weights": [1] * 7, "duration": 4}]}
        model_response = {"candidates": [{"content": {"parts": [{"text": json.dumps(proposal)}]}}],
                          "usageMetadata": {"totalTokenCount": 305}}
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}), patch("robotics.gemini.urlopen") as urlopen:
            from io import StringIO
            urlopen.return_value = StringIO(json.dumps(model_response))
            skill, log = propose({"generation": 1}, "mock")
            request = urlopen.call_args.args[0]
        self.assertIn(MODEL, request.full_url)
        self.assertNotIn("test-key", request.full_url)
        self.assertEqual(skill.phases[0][1], 4)
        self.assertEqual(log["usage"]["totalTokenCount"], 305)


if __name__ == "__main__":
    unittest.main()
