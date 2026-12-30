"""Treatment, seed and reading checks for the study of the remaining gap."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(all(find_spec(name) for name in ("gymnasium", "torch", "numpy", "mujoco")),
                     "The study requires the embodied environment and MuJoCo")
class GapTests(unittest.TestCase):
    def test_discard_differs_from_unused_only_in_its_replay(self):
        import torch
        from embodied.gap import ARMS, DiscardLearner
        from embodied.lifetime import LIFETIME
        from embodied.mechanism import primitive_updates
        from embodied.tuning import ScheduledLearner, stage_run

        torch.set_num_threads(1)
        practice, sizes = [], []
        for name, learner in (("unused", ScheduledLearner), ("discard", DiscardLearner)):
            agent = learner(96 + 281, 2)
            stage = stage_run(agent, ARMS[name], 96, 0, LIFETIME[0], 1800)
            self.assertEqual(agent.updates, 2 * primitive_updates(1788))
            self.assertGreater(stage["counts"]["discovery"], 0)
            self.assertTrue(all(row[1] < 7 for row in agent.buffer))
            practice.append(sum(w[1] for w in stage["maps_and_steps"]))
            sizes.append(len(agent.buffer))
        self.assertEqual(sizes, [1788, practice[1]])

    def test_fewer_practices_like_primitive_with_the_updates_of_search_only(self):
        from embodied.gap import REVERSE, load_reverse, reverse

        with TemporaryDirectory() as folder:
            path = Path(folder)
            reverse(97, path)
            row, = load_reverse(path, (97,))  # Also requires equal updates in every stage.
            records = {n: json.loads((path / f"97_{n}.json").read_text(encoding="utf-8")) for n in REVERSE}
            self.assertEqual(sorted(p.name for p in path.iterdir()),
                             sorted(f"97_{n}.{s}" for n in REVERSE for s in ("json", "pt")))
        self.assertEqual(row["fewer_updates"], row["shadow_updates"])
        self.assertLess(row["fewer_updates"], row["primitive_updates"])
        steps = {n: sum(w[1] for s in r["stages"] for w in s["maps_and_steps"]) for n, r in records.items()}
        self.assertEqual(steps["fewer"], steps["primitive"])
        self.assertGreater(steps["fewer"], steps["shadow"])

    def test_new_seeds_are_unused(self):
        from embodied import final, gap, matched, mechanism, repeat, tuning

        used = {*matched.MAIN_SEEDS, *mechanism.MAIN_SEEDS, *mechanism.DEVELOPMENT_SEEDS, *tuning.TUNING_SEEDS,
                *tuning.DEVELOPMENT_SEEDS, *final.MAIN_SEEDS, *repeat.MAIN_SEEDS}
        self.assertEqual(len(set(gap.REVERSE_SEEDS)), 400)
        self.assertFalse(used & set(gap.REVERSE_SEEDS))
        self.assertEqual((gap.SAVED_SEEDS, gap.NEW_SEEDS), (final.MAIN_SEEDS, repeat.MAIN_SEEDS))

    def test_readings_follow_the_protocol(self):
        from embodied.gap import SOURCE, reading

        loss, nothing, wide = (-6, -1), (-1, 2), (-4, 2)
        self.assertEqual(reading(loss, nothing, SOURCE), SOURCE[0])
        self.assertEqual(reading(nothing, loss, SOURCE), SOURCE[1])
        self.assertEqual(reading(loss, loss, SOURCE), SOURCE[2])
        for pair in ((loss, wide), (nothing, nothing), ((1, 3), loss), (loss, (1, 4))):
            self.assertEqual(reading(*pair, SOURCE), "Unresolved")

    def test_differences_pair_seeds_and_average_budgets(self):
        from embodied.gap import NEW_SEEDS, SAVED_SEEDS, differences, share

        table = [{"seed": seed, "mujoco:unused_1x_2u": .5, "mujoco:unused_3x_1u": .7, "mujoco:reuse_1x_2u_off": .6,
                  "mujoco:reuse_3x_1u_off": .7 + bonus} for seed, bonus in ((600, .1), (1000, .3))]
        self.assertAlmostEqual(differences(table, "mujoco", "reuse", "unused", seeds=SAVED_SEEDS)[0], 10)
        self.assertAlmostEqual(differences(table, "mujoco", "reuse", "unused", seeds=NEW_SEEDS)[0], 20)
        point, (low, high) = share([{"primitive_success": .4, "fewer_success": .3, "shadow_success": .2}] * 3)
        for value in (point, low, high):
            self.assertAlmostEqual(value, .5)

    def test_other_studies_are_left_alone(self):
        from embodied import gap, mechanism, tuning

        self.assertEqual(set(tuning.ARMS), {"primitive", "reuse"})
        self.assertNotIn("fewer", mechanism.ARMS)
        self.assertIsNot(tuning.ScheduledLearner, gap.DiscardLearner)


if __name__ == "__main__":
    unittest.main()
