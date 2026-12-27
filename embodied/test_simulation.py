"""Focused verification of dynamics, procedural worlds, and evaluation splits."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gymnasium.utils.env_checker import check_env
import numpy as np
import torch

from .environment import NavigationEnv, assay_mobility
from .learning import Learner, Skill
from .lifetime import SPLITS, seeds_for
from .physics import PhysicsEnv
from .worlds import FAMILIES, build_world


class EnvironmentTests(unittest.TestCase):
    def test_all_families_have_seeded_variation_and_valid_observations(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                world = build_world(family, 2)
                self.assertEqual(world, build_world(family, 2))
                self.assertNotEqual((world.start, world.goal), (build_world(family, 3).start, build_world(family, 3).goal))
                env = NavigationEnv(family)
                obs, _ = env.reset(seed=2)
                self.assertTrue(env.observation_space.contains(obs))
                for action in (1, 3, 0, 2):
                    obs, _, _, _, _ = env.step(action)
                    self.assertTrue(np.isfinite(obs).all() and env.observation_space.contains(obs))
        check_env(NavigationEnv(), skip_render_check=True)

    def test_different_family_mechanics(self):
        forest = build_world("forest", 5)
        ice = build_world("ice", 5)
        desert = build_world("desert", 5)
        self.assertLess(ice.traction, forest.traction)
        self.assertGreater(desert.drag, forest.drag)
        self.assertLess(desert.battery, forest.battery)
        self.assertGreater(len(build_world("mall", 5).actors), len(build_world("hospital", 5).actors))
        gate = build_world("disaster", 5).gates[0]
        self.assertFalse(gate.closed(gate.activation - 0.01))
        self.assertTrue(gate.closed(gate.activation + 0.01))
        periodic = build_world("construction", 5).gates[0]
        self.assertFalse(periodic.closed(periodic.activation + periodic.duration + .02))
        self.assertTrue(periodic.closed(periodic.activation + periodic.period + .02))
        flooded = build_world("flood", 5)
        surface = flooded.surfaces[0]
        x, y, xx, yy = surface.box
        center = ((x+xx)/2, (y+yy)/2)
        self.assertNotEqual(flooded.terrain(center, 0), flooded.terrain(center, surface.activation + .2))
        self.assertLess(build_world("unknown_planet", 5).gravity, 1.0)
        self.assertTrue(all(actor.kind == "peer" for actor in build_world("multi_robot", 5).actors))

    def test_acceleration_charging_elevator_and_sensor_outage(self):
        env = NavigationEnv("multi_floor")
        env.reset(seed=10)
        env.step(1)
        self.assertGreater(env.speed, 0.0)
        self.assertLess(env.speed, 2.1)
        env.point, env.speed, env.battery = env.world.charger, 0, .35
        env.step(0)
        self.assertGreater(env.battery, .35)
        env.point, env.speed = env.world.elevator, 0
        for _ in range(4):
            env.step(0)
        self.assertEqual(env.floor, 1)
        env.damage, env.ticks = .35, 0
        self.assertTrue(np.all(env.observe()[-7:] == -1))

    def test_empirical_mobility_differs_between_warehouse_and_ice(self):
        dry, _ = assay_mobility("warehouse", 10)
        slippery, _ = assay_mobility("ice", 10)
        self.assertGreater(dry, slippery + .25)


class ExperimentTests(unittest.TestCase):
    def test_seed_partitions(self):
        seen = set()
        for agent_seed in (0, 1, 20, 100):
            for family in FAMILIES:
                for split in SPLITS:
                    selected = set(seeds_for(agent_seed, family, split, 8, 5))
                    self.assertTrue(selected.isdisjoint(seen))
                    seen.update(selected)
        self.assertEqual(seeds_for(1, "warehouse", "test", 8, 0),
                         seeds_for(1, "warehouse", "test", 8, 5))

    def test_gemini_hypotheses_are_bounded_primitives(self):
        from .reasoning import proposal

        observation = NavigationEnv("warehouse").reset(seed=4)[0]
        verified = proposal({"hypothesis": "Brake before turning", "actions": [0, 3]}, observation, "warehouse")
        self.assertEqual(verified.actions, (0, 3))
        for actions in ([0, 9], [True, 1], [1], [1] * 6):
            with self.assertRaises(ValueError):
                proposal({"hypothesis": "Unit-test hypothesis", "actions": actions}, observation, "warehouse")

    def test_persisted_network_and_option_replay(self):
        torch.set_num_threads(1)
        policy = Learner(5)
        env = NavigationEnv("warehouse")
        obs, _ = env.reset(seed=42)
        policy.skills.append(Skill((1, 0, 1), (1, 0, .6, 0, 1, 1, 1), "warehouse", "trajectory", .8, 4))
        first = policy.choose(obs)
        policy.episode("warehouse", 44, .8, learn=True, epsilon=.45)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "policy.pt"
            policy.save(path)
            restored = Learner.load(path)
            self.assertEqual(restored.skills, policy.skills)
            self.assertEqual(restored.choose(obs), policy.choose(obs))
            self.assertEqual(len(restored.buffer), len(policy.buffer))
            self.assertIsInstance(first, int)


class PhysicsTests(unittest.TestCase):
    def test_contact_engine_accelerates_and_brakes(self):
        env = PhysicsEnv("warehouse")
        env.reset(seed=8)
        for _ in range(8):
            env.step(1)
        self.assertGreater(env.point[0], env.world.start[0] + 1.0)
        speed = env.speed
        for _ in range(8):
            env.step(0)
        self.assertLess(abs(env.speed), speed / 3)
        self.assertGreater(env.wheel_travel, 1.0)
        self.assertGreater(env.data.time, 2.5)


if __name__ == "__main__":
    unittest.main()
