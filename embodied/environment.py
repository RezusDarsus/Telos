"""Gymnasium environment for local, continuous robot navigation."""

from math import atan2, cos, hypot, pi, sin, sqrt, tanh
from random import Random

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .worlds import Box, CONTROL_INTERVAL, HEIGHT, LIDAR_ANGLES, WIDTH, build_world, sensors_direction

STEP_TIME = CONTROL_INTERVAL
ROBOT_RADIUS = 0.27
MAX_STEPS = 140
RAYS = LIDAR_ANGLES
CONTROLS = ((0.0, 0.0), (1.0, 0.0), (-0.62, 0.0), (0.0, 1.0), (0.0, -1.0),
            (0.70, 0.65), (0.70, -0.65))
ACTION_NAMES = ("brake", "forward", "reverse", "turn left", "turn right", "arc left", "arc right")
FEATURES = ("goal_cos", "goal_sin", "goal_range", "charger_cos", "charger_sin", "charger_range",
            "velocity", "yaw_rate", "battery", "floor_gap", "lift_cos", "lift_sin", "lift_range",
            "damage", "lidar_missing", "mobility_hint", "flow") + tuple(f"ray_{i}" for i in range(len(RAYS)))


def clamp(value, low, high):
    return min(max(value, low), high)


def distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def inside_box(point, box: Box, inflation=0.0):
    x, y = point
    x0, y0, x1, y1 = box
    return x0 - inflation <= x <= x1 + inflation and y0 - inflation <= y <= y1 + inflation


def ray_box(x, y, dx, dy, box: Box):
    t_min, t_max = 0.0, 100.0
    for p, v, low, high in ((x, dx, box[0], box[2]), (y, dy, box[1], box[3])):
        if abs(v) < 1e-8:
            if not low <= p <= high:
                return 100.0
            continue
        entry, exit = (low - p) / v, (high - p) / v
        t_min = max(t_min, min(entry, exit))
        t_max = min(t_max, max(entry, exit))
        if t_max < t_min:
            return 100.0
    return t_min


def ray_circle(x, y, dx, dy, ox, oy, radius):
    a, b = ox - x, oy - y
    along = a * dx + b * dy
    across_sq = a * a + b * b - along * along
    if along > 0 and across_sq < radius * radius:
        return max(0.0, along - sqrt(max(0.0, radius * radius - across_sq)))
    return 100.0


class NavigationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, family="warehouse", horizon=MAX_STEPS):
        super().__init__()
        self.family = family
        self.horizon = horizon
        self.action_space = spaces.Discrete(len(CONTROLS))
        self.observation_space = spaces.Box(-1, 1, (len(FEATURES),), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        world_seed = int(self.np_random.integers(0, 2**31)) if seed is None else seed
        self.world = build_world(options.get("family", self.family), world_seed)
        self.point = self.world.start
        self.heading = float(options.get("heading", 0.0))
        self.battery = self.world.battery
        self.speed = self.yaw = self.damage = self.elapsed = 0.0
        self.charge_total = self.energy = 0.0
        self.floor = self.ticks = self.contacts = self.lift_ticks = 0
        self.mobility_hint = float(options.get("mobility_hint", 0.75))
        self.previous_heading = self.heading
        self.last_forward = 0.0
        self.terminated = self.truncated = self.success = False
        self.last_clearance = 1.0
        return self.observe(), self.info()

    def actors(self, time=None):
        if self.floor:
            return ()
        time = self.elapsed if time is None else time
        return tuple((*actor.center(time, self.point), actor.radius, actor.kind) for actor in self.world.actors)

    def metric(self):
        return distance(self.point, self.world.goal) + 3.0 * (self.floor != self.world.floor_goal)

    def at_goal(self):
        return self.floor == self.world.floor_goal and distance(self.point, self.world.goal) <= 0.66

    def collide(self, point, walls, actors):
        x, y = point
        if not ROBOT_RADIUS <= x <= WIDTH - ROBOT_RADIUS or not ROBOT_RADIUS <= y <= HEIGHT - ROBOT_RADIUS:
            return True
        if any(inside_box(point, box, ROBOT_RADIUS) for box in walls):
            return True
        return any((x - ox) ** 2 + (y - oy) ** 2 < (radius + ROBOT_RADIUS) ** 2
                   for ox, oy, radius, _ in actors)

    def step(self, action):
        if self.terminated or self.truncated:
            raise RuntimeError("Reset before stepping a finished episode.")
        if not self.action_space.contains(action):
            raise ValueError("Unknown primitive.")
        throttle, turn = CONTROLS[action]
        before, old = self.metric(), self.point
        world = self.world
        traction, drag = world.terrain(old, self.elapsed)
        grip = clamp(traction * sqrt(world.gravity), 0.12, 1.0)
        mass = 1.0 + world.payload
        health = clamp(1.0 - world.wear - self.damage, 0.22, 1.0)
        target = throttle * 2.10 * health / (1 + 0.27 * world.payload)
        deceleration = 3.9 if throttle == 0 else 2.7
        limit = deceleration * grip / mass * STEP_TIME
        self.speed += clamp(target - self.speed, -limit, limit)
        self.yaw += clamp(turn * 1.80 * health - self.yaw, -5.4 * grip * STEP_TIME, 5.4 * grip * STEP_TIME)
        self.previous_heading = self.heading
        self.heading = (self.heading + self.yaw * STEP_TIME * (0.50 + 0.50 * grip) + pi) % (2 * pi) - pi
        lateral = (1 - grip) * self.yaw * self.speed * 0.18
        dx = (cos(self.heading) * self.speed + sin(self.heading) * lateral) * STEP_TIME
        dy = (sin(self.heading) * self.speed - cos(self.heading) * lateral) * STEP_TIME
        self.elapsed += STEP_TIME
        self.ticks += 1
        walls = world.barriers(self.floor, self.elapsed)
        actors = self.actors()
        intermediate = (old[0] + dx / 2, old[1] + dy / 2)
        intended = (old[0] + dx, old[1] + dy)
        hit = self.collide(intended, walls, actors) or self.collide(intermediate, walls, actors)
        if hit:
            self.speed *= -0.09
            self.damage = min(0.42, self.damage + 0.022)
            self.contacts += 1
        else:
            self.point = intended
        self.last_forward = distance(old, self.point)
        expenditure = (0.00075 + (abs(throttle) * 0.0040 + abs(turn) * 0.00110) * drag
                       * mass / max(0.36, health) + 0.00055 * abs(self.speed)) * (STEP_TIME / 0.18)
        self.energy += expenditure
        self.battery = max(0, self.battery - expenditure)
        gain = 0.0
        if self.floor == 0 and distance(self.point, world.charger) < 0.67 and abs(self.speed) < 0.32:
            gain = min(0.065, 1.0 - self.battery)
            self.battery += gain
            self.charge_total += gain
        if world.elevator and self.floor == 0 and distance(self.point, world.elevator) < 0.65 and abs(self.speed) < 0.32:
            self.lift_ticks += 1
            if self.lift_ticks >= 4:
                self.floor = 1
        else:
            self.lift_ticks = 0
        self.success = self.at_goal()
        self.terminated = bool(self.success or self.battery <= 0 or self.contacts >= 12)
        self.truncated = self.ticks >= self.horizon and not self.terminated
        reward = (0.86 * (before - self.metric()) - 0.034 - 1.65 * expenditure - 0.62 * hit
                  + 0.9 * gain + 10.0 * self.success)
        return self.observe(), float(reward), self.terminated, self.truncated, self.info()

    def observe(self):
        world = self.world
        x, y = self.point

        def bearing(point):
            a = atan2(point[1] - y, point[0] - x) - self.heading
            return cos(a), sin(a), min(1.0, distance(self.point, point) / 15.0)

        walls, actors = world.barriers(self.floor, self.elapsed), self.actors()
        missing = self.np_random.random() < world.outage or (self.damage > 0.28 and self.ticks % 11 < 3)
        readings = []
        for angle in RAYS:
            if missing:
                readings.append(-1.0)
                continue
            dx, dy = sensors_direction(self.heading, angle)
            edge = min((WIDTH - x) / dx if dx > 1e-8 else (-x / dx if dx < -1e-8 else 100),
                       (HEIGHT - y) / dy if dy > 1e-8 else (-y / dy if dy < -1e-8 else 100))
            reading = min(world.sensor_range, edge)
            for box in walls:
                reading = min(reading, ray_box(x, y, dx, dy, box))
            for ox, oy, radius, _ in actors:
                reading = min(reading, ray_circle(x, y, dx, dy, ox, oy, radius))
            readings.append(clamp(reading / world.sensor_range + self.np_random.normal(0, world.noise), 0, 1))
        clearance = self.last_clearance if missing else readings[len(RAYS) // 2]
        flow = clamp(4 * (self.last_clearance - clearance), -1, 1)
        self.last_clearance = clearance
        lift = bearing(world.elevator) if world.elevator and self.floor == 0 else (0, 0, 0)
        return np.array((*bearing(world.goal), *bearing(world.charger), tanh(self.speed), tanh(self.yaw),
                         self.battery, float(self.world.floor_goal - self.floor), *lift,
                         self.damage, float(missing), clamp(self.mobility_hint / 2, 0, 1), flow, *readings),
                        dtype=np.float32)

    def info(self):
        return {"success": self.success, "steps": self.ticks, "contacts": self.contacts,
                "energy": self.energy, "charge": self.charge_total, "goal_distance": self.metric(),
                "x": self.point[0], "y": self.point[1], "yaw": self.heading, "speed": self.speed,
                "battery": self.battery, "floor": self.floor, "damage": self.damage}

    def frame(self):
        return {**self.info(), "walls": self.world.barriers(self.floor, self.elapsed),
                "actors": self.actors(), "charger": self.world.charger, "goal": self.world.goal,
                "elevator": self.world.elevator, "floor_goal": self.world.floor_goal}


def assay_mobility(family, seed):
    """Estimate initial acceleration using measured displacement on clear starts."""
    env = NavigationEnv(family)
    measurements = []
    for repeat in range(4):
        env.reset(seed=seed + repeat, options={"heading": 0.0})
        rng = Random(seed * 13 + repeat)
        displacement = []
        for _ in range(3):
            previous = env.point
            env.step(1)
            displacement.append(distance(env.point, previous) + rng.gauss(0, 0.002))
        # Least-squares fit for constant acceleration with semi-implicit Euler.
        slope = sum((index + 1) * value for index, value in enumerate(displacement)) / 14
        measurements.append(max(0.0, slope / STEP_TIME ** 2))
    return float(np.median(measurements)), measurements
