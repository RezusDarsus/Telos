"""Speed changes, early stopping, record checks and decision rules of the diagnosis study."""

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "results/final-dev"
CALIBRATION = 90_500_000


@unittest.skipUnless(all(find_spec(name) for name in ("gymnasium", "torch", "numpy", "mujoco")),
                     "The diagnosis requires the embodied environment and MuJoCo")
class DiagnosisTests(unittest.TestCase):
    def test_changed_speeds_match_the_other_simulator(self):
        from embodied import diagnosis as d, environment

        def reading(engine):
            with patch.object(environment, "NavigationEnv", engine):
                return sum(d.assay_mobility("warehouse", CALIBRATION + 10 * i)[0] for i in range(12)) / 12

        self.assertAlmostEqual(reading(d.SlowedPhysics), reading(d.NavigationEnv), delta=.05)
        self.assertAlmostEqual(reading(d.QuickenedNavigation), reading(d.PhysicsEnv), delta=.05)

    def test_speed_change_leaves_turning_and_maps_alone(self):
        from embodied import diagnosis as d

        for changed, plain in ((d.SlowedPhysics, d.PhysicsEnv), (d.QuickenedNavigation, d.NavigationEnv)):
            a, b = changed("warehouse"), plain("warehouse")
            self.assertTrue((a.reset(seed=CALIBRATION)[0] == b.reset(seed=CALIBRATION)[0]).all())
            self.assertEqual(a.world, b.world)
            for _ in range(3):
                a.step(3), b.step(3)
            self.assertAlmostEqual(a.heading, b.heading, places=4)

    def test_quickened_robot_reaches_the_intended_speed(self):
        from embodied import diagnosis as d

        env = d.QuickenedNavigation("warehouse")
        env.reset(seed=CALIBRATION)
        top, change = 2.08 * d.physical_health(env), d.QUICK_ACCELERATION * d.STEP_TIME
        for expected in (change, 2 * change):
            env.step(1)
            self.assertAlmostEqual(env.speed, min(top, expected), places=6)
        env.step(0)
        self.assertAlmostEqual(env.speed, min(top, 2 * change) - change, places=6)

    def scripted(self, sequence):
        """A policy that calls its only skill on every decision."""
        from embodied.learning import PRIMITIVES
        return SimpleNamespace(skills=[SimpleNamespace(actions=sequence)],
                               choose=lambda obs, primitives_only: 0 if primitives_only else PRIMITIVES)

    def test_stop_rules(self):
        from embodied import diagnosis as d

        agent = self.scripted((3, 4, 3, 4))
        full, every, off = (d.drive(d.NavigationEnv, "warehouse", CALIBRATION, 1.5, agent, skills, stop) for skills, stop
                            in ((True, d.never), (True, d.always), (False, d.never)))
        self.assertEqual((full["steps"], full["option_calls"], full["stops"]), (140, 35, 0))
        self.assertEqual((every["steps"], every["option_calls"]), (140, 140))
        self.assertEqual(every["skill_steps"], 140)
        self.assertEqual((off["option_calls"], off["skill_steps"]), (0, 0))
        obs = [1.0] * 24
        self.assertFalse(d.front_close(obs))
        for value in (.2, -1):
            obs[d.FRONT] = value
            self.assertTrue(d.front_close(obs))

    @unittest.skipUnless(SOURCE.exists(), "Development checkpoints are absent")
    def test_driver_matches_the_published_episode_loop(self):
        from embodied import diagnosis as d, learning
        from embodied.crosscheck import restore
        from embodied.physics import rollout

        agent, hint = restore(SOURCE, 96, "reuse_1x_2u")
        for engine in d.ENGINES.values():
            for seed in range(CALIBRATION, CALIBRATION + 4):
                for skills in (True, False):
                    with patch.object(learning, "NavigationEnv", engine):
                        old = agent.episode("warehouse", seed, hint, primitives_only=not skills)
                    new = d.drive(engine, "warehouse", seed, hint, agent, skills)
                    self.assertEqual([new[f] for f in d.FIELDS[1:]], [old[f] for f in d.FIELDS[1:]])
                env = engine("warehouse")
                env.validation_seed = seed
                old, new = rollout(env)[0], d.drive(engine, "warehouse", seed, None)
                self.assertEqual([new[f] for f in d.FIELDS[1:]], [old[f] for f in d.FIELDS[1:]])

    def test_decision_rules(self):
        from embodied.diagnosis import induced, overall

        self.assertEqual(induced((-4, -1), (-6, -2)), "Produces the loss")
        self.assertEqual(induced((-2, 1), (-6, -2)), "Reduces the benefit of skills")
        self.assertIn("at most small", induced((0, 3), (-1, 1)))
        self.assertEqual(induced((-4, 3), (-6, 1)), "No support")
        full, part, none = "Accounts for the loss", "Accounts for part of the loss", "No support"
        self.assertIn("main cause", overall([full, full], ["Produces the loss", "Reduces the benefit of skills"]))
        self.assertIn("contributes", overall([full, full], ["Produces the loss", none]))
        self.assertIn("contributes", overall([part, none], [none, none]))
        self.assertIn("not supported", overall([none, none], ["Produces the loss"] * 2))

    def test_plan_covers_every_condition(self):
        from embodied import diagnosis as d

        self.assertEqual([len(d.expected(part)) for part in d.PARTS], [2, 4, 10])
        self.assertEqual(len(d.CELLS), 6)
        self.assertEqual(set(d.SKILLED), {"reuse_1x_2u", "reuse_3x_1u"})
        self.assertEqual(len(set(d.other_maps(600, "ice")) & set(d.seeds_for(600, "ice", "test", 50))), 0)


if __name__ == "__main__":
    unittest.main()
