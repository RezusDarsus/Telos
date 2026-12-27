"""MuJoCo contact dynamics and held-out closed-loop policy validation."""

import json
from math import atan2, cos, sin, sqrt
from pathlib import Path

import mujoco
import numpy as np

from .environment import CONTROLS, STEP_TIME, NavigationEnv, distance
from .worlds import HEIGHT, WIDTH, build_world

SUBSTEPS = 36


def box_geom(box, name, height=0.55, color="0.22 0.33 0.46 1"):
    x0, y0, x1, y1 = box
    return (f'<geom name="{name}" type="box" group="2" rgba="{color}" '
            f'pos="{(x0 + x1) / 2} {(y0 + y1) / 2} {height}" '
            f'size="{(x1 - x0) / 2} {(y1 - y0) / 2} {height}"/>')


def model_source(world):
    walls = list(world.walls[0]) + [(-0.18, -0.20, 0, HEIGHT + 0.20),
                                     (WIDTH, -0.20, WIDTH + 0.18, HEIGHT + 0.20),
                                     (0, -0.20, WIDTH, 0), (0, HEIGHT, WIDTH, HEIGHT + 0.20)]
    static_geoms = "".join(box_geom(box, f"wall{i}") for i, box in enumerate(walls))
    actors = []
    for i, actor in enumerate(world.actors):
        x, y = actor.center(0, world.start)
        actors.append(f'<body name="dynamic{i}" mocap="true" pos="{x} {y} 0.26">'
                      f'<geom name="actor{i}" type="cylinder" group="2" size="{actor.radius} 0.26" '
                      'rgba="0.90 0.43 0.17 1"/></body>')
    for i, gate in enumerate(world.gates):
        actors.append(f'<body name="gate{i}" mocap="true">'
                      f'{box_geom(gate.box, f"gate_geom{i}", color="0.78 0.30 0.24 1")}</body>')
    surfaces = []
    for i, surface in enumerate(world.surfaces):
        x0, y0, x1, y1 = surface.box
        friction = max(0.035, world.traction * surface.traction * 0.84)
        # Raised three-millimetre tiles allow distinct contact material coefficients.
        surfaces.append(f'<geom name="surface{i}" type="box" group="0" '
                        f'pos="{(x0+x1)/2} {(y0+y1)/2} 0.0015" size="{(x1-x0)/2} {(y1-y0)/2} 0.0015" '
                        f'friction="{friction} 0.004 0.0002" priority="2" rgba="0.76 0.87 0.90 1"/>')
    friction = max(0.035, world.traction * (0.45 if world.family == "ice" else 1.12))
    x, y = world.start
    gx, gy = world.goal
    cx, cy = world.charger
    return f"""<mujoco model="differential robot in {world.family}">
      <compiler angle="radian"/>
      <option timestep="0.005" gravity="0 0 {-9.81 * world.gravity}" integrator="implicitfast"/>
      <visual><global offwidth="960" offheight="620"/><headlight ambient=".6 .6 .6" diffuse=".7 .7 .7"/></visual>
      <asset><texture name="floor-grid" type="2d" builtin="checker" rgb1=".86 .9 .95" rgb2=".93 .95 .98"
          width="128" height="128"/><material name="floor" texture="floor-grid" texrepeat="14 10" reflectance=".02"/></asset>
      <worldbody>
        <light pos="4 3 10" dir="0 0 -1" diffuse=".8 .8 .8" directional="true"/>
        <geom name="floor" type="plane" size="17 13 .1" material="floor" priority="1"
              friction="{friction} .004 .0002" group="0"/>
        <geom name="goal" type="cylinder" size=".61 .004" pos="{gx} {gy} .004" contype="0" conaffinity="0"
              rgba=".15 .66 .35 .72"/>
        <geom name="charger" type="cylinder" size=".62 .004" pos="{cx} {cy} .004" contype="0" conaffinity="0"
              rgba=".98 .74 .11 .82"/>
        {static_geoms}
        {''.join(actors)}
        {''.join(surfaces)}
        <body name="robot" pos="{x} {y} .193">
          <freejoint/>
          <geom name="chassis" type="box" size=".25 .203 .075" group="1" mass="{3.3 + 1.25 * world.payload}"
                rgba=".08 .34 .86 1"/>
          <geom name="nose" type="box" pos=".17 0 .082" size=".069 .096 .01" mass=".018"
                group="1" rgba=".98 .98 .98 1" contype="0" conaffinity="0"/>
          <geom name="caster_front" type="sphere" pos=".244 0 -.154" size=".038" mass=".05"
                group="1" friction=".05 .002 .0001" priority="3" rgba=".19 .22 .27 1"/>
          <geom name="caster_back" type="sphere" pos="-.244 0 -.154" size=".038" mass=".05"
                group="1" friction=".05 .002 .0001" priority="3" rgba=".19 .22 .27 1"/>
          <body name="wheel_l" pos="0 .232 -.043">
            <joint name="left" axis="0 1 0" damping=".03" armature=".006"/>
            <geom name="tire_l" type="cylinder" size=".15 .036" euler="1.570796 0 0"
                  group="1" mass=".32" friction="1.15 .004 .0002" rgba=".08 .09 .12 1"/>
          </body>
          <body name="wheel_r" pos="0 -.232 -.043">
            <joint name="right" axis="0 1 0" damping=".03" armature=".006"/>
            <geom name="tire_r" type="cylinder" size=".15 .036" euler="1.570796 0 0"
                  group="1" mass=".32" friction="1.15 .004 .0002" rgba=".08 .09 .12 1"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <velocity name="drive_l" joint="left" kv="1.3" ctrlrange="-20 20" forcerange="-3.2 3.2"/>
        <velocity name="drive_r" joint="right" kv="1.3" ctrlrange="-20 20" forcerange="-3.2 3.2"/>
      </actuator>
    </mujoco>"""


class PhysicsEnv(NavigationEnv):
    """Robot state and motion come from MuJoCo. The ranging interface matches training."""
    def reset(self, *, seed=None, options=None):
        reading, info = super().reset(seed=seed, options=options)
        if self.world.elevator:
            raise ValueError("The physical validation uses single-floor families.")
        self.model = mujoco.MjModel.from_xml_string(model_source(self.world))
        self.data = mujoco.MjData(self.model)
        self.robot_id = self.model.body("robot").id
        self.actor_ids = [self.model.body(f"dynamic{i}").mocapid[0] for i in range(len(self.world.actors))]
        self.gate_ids = [self.model.body(f"gate{i}").mocapid[0] for i in range(len(self.world.gates))]
        groups = self.model.geom_group
        self.robot_ids = set(np.flatnonzero(groups == 1))
        self.obstacle_ids = set(np.flatnonzero(groups == 2))
        self.physics_contacts = 0
        self.wheel_travel = 0.0
        self.sync_dynamic(0.0)
        mujoco.mj_forward(self.model, self.data)
        return reading, info

    def sync_dynamic(self, time):
        for index, actor in zip(self.actor_ids, self.world.actors):
            x, y = actor.center(time, self.point)
            self.data.mocap_pos[index] = (x, y, 0.26)
        for index, gate in zip(self.gate_ids, self.world.gates):
            self.data.mocap_pos[index] = (0, 0, 0 if gate.closed(time) else -3.0)

    def step(self, action):
        if self.terminated or self.truncated:
            raise RuntimeError("Reset before stepping a finished episode.")
        if not self.action_space.contains(action):
            raise ValueError("Unknown primitive.")
        throttle, turn = CONTROLS[action]
        health = max(0.30, 1.0 - self.world.wear - self.damage)
        self.data.ctrl[:] = (((2.08 * throttle - 0.45 * turn) * health) / .15,
                             ((2.08 * throttle + 0.45 * turn) * health) / .15)
        old, before = self.point, self.metric()
        had_contact = False
        motor_energy = 0.0
        for batch in range(6):
            self.sync_dynamic(self.elapsed + batch * STEP_TIME / 6)
            mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS // 6)
            motor_energy += float(np.sum(np.abs(self.data.actuator_force * self.data.actuator_velocity))) * STEP_TIME / 6
            self.wheel_travel += float(np.mean(np.abs(self.data.actuator_velocity))) * 0.15 * STEP_TIME / 6
            had_contact |= any(((contact.geom1 in self.robot_ids and contact.geom2 in self.obstacle_ids)
                               or (contact.geom2 in self.robot_ids and contact.geom1 in self.obstacle_ids))
                               for contact in self.data.contact)
        mujoco.mj_forward(self.model, self.data)
        self.elapsed += STEP_TIME
        self.ticks += 1
        if had_contact:
            self.contacts += 1
            self.physics_contacts += 1
            self.damage = min(.42, self.damage + .023)
        xyz = self.data.xpos[self.robot_id]
        orientation = self.data.xmat[self.robot_id]
        self.point = float(xyz[0]), float(xyz[1])
        self.heading = atan2(orientation[3], orientation[0])
        self.speed = float(self.data.qvel[0] * cos(self.heading) + self.data.qvel[1] * sin(self.heading))
        self.yaw = float(self.data.qvel[5])
        self.last_forward = distance(old, self.point)
        expenditure = 0.0011 + motor_energy / 1020 + 0.0018 * abs(throttle) * self.world.drag
        self.battery = max(0.0, self.battery - expenditure)
        self.energy += expenditure
        gain = 0.0
        if distance(self.point, self.world.charger) < .67 and abs(self.speed) < .32:
            gain = min(.065, 1 - self.battery)
            self.battery += gain
            self.charge_total += gain
        self.success = self.at_goal()
        self.terminated = bool(self.success or self.battery <= 0 or self.contacts >= 12 or orientation[8] < 0.60)
        self.truncated = self.ticks >= self.horizon and not self.terminated
        reward = .86 * (before - self.metric()) - .034 - 1.65 * expenditure - .62 * had_contact + .9 * gain + 10 * self.success
        return self.observe(), reward, self.terminated, self.truncated, self.info()


def reactive(obs):
    bearing = atan2(float(obs[1]), float(obs[0]))
    front = float(obs[20])
    if front == -1:
        return 0
    if front < 0.24:
        return 3 if obs[17:20].sum() < obs[21:24].sum() else 4
    if abs(bearing) > .55:
        return 3 if bearing > 0 else 4
    if abs(bearing) > .135:
        return 5 if bearing > 0 else 6
    return 1


def rollout(env, agent=None):
    obs, _ = env.reset(seed=env.validation_seed)
    calls = 0
    history = [env.frame() | {"action": None, "skill": None}]
    while not (env.terminated or env.truncated):
        index = None
        if agent is None:
            actions = (reactive(obs),)
        else:
            action = agent.choose(obs)
            if action >= len(CONTROLS):
                index = action - len(CONTROLS)
                actions = agent.skills[index].actions
                calls += 1
            else:
                actions = (action,)
        for value in actions:
            obs, _, done, timeout, _ = env.step(value)
            history.append(env.frame() | {"action": value, "skill": index})
            if done or timeout:
                break
    return env.info() | {"option_calls": calls, "wheel_travel": getattr(env, "wheel_travel", None)}, history


def validate(output: Path, campaign: Path | None, show: bool):
    from statistics import mean

    output.mkdir(parents=True, exist_ok=False)
    records, sample = [], None
    policies = [("reactive", None)]
    if campaign:
        from .learning import Learner
        policies.extend((path.parent.name, Learner.load(path)) for path in sorted(campaign.glob("lifelong*/final.pt")))
    for family_index, family in enumerate(("warehouse", "forest", "ice", "disaster", "unknown_planet")):
        for seed in range(2):
            scenario_seed = 90_100_000 + family_index * 100 + seed
            for label, policy in policies:
                for engine in (NavigationEnv, PhysicsEnv):
                    env = engine(family)
                    env.validation_seed = scenario_seed
                    result, trace = rollout(env, policy)
                    records.append({"family": family, "scenario_seed": scenario_seed, "policy": label,
                                    "engine": "mujoco" if engine is PhysicsEnv else "fast", **result})
                    if engine is PhysicsEnv and family == "warehouse" and label == "reactive" and seed == 0:
                        sample = env
                        (output / "replay.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
    # Identical command sequence on two materials from a clear start.
    assay = []
    for family in ("warehouse", "ice"):
        env = PhysicsEnv(family)
        env.reset(seed=90_200_000)
        speeds = []
        for control in (1,) * 8 + (0,) * 8:
            env.step(control)
            speeds.append(env.speed)
        assay.append({"family": family, "speed_after_acceleration": speeds[7], "speed_after_brake": speeds[-1],
                      "distance": distance(env.point, env.world.start), "wheel_travel": env.wheel_travel,
                      "samples": speeds})
    result = {"mujoco_version": mujoco.__version__, "episodes": records, "drivetrain_assay": assay}
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    details = ["# Held-out MuJoCo validation", "",
               "The fast simulator and MuJoCo ran each controller in closed loop on the same held-out scenario seeds. "
               "MuJoCo integrates wheel joint dynamics and contact. The ranging and high-level battery interfaces are shared.",
               "", "| Policy | Engine | Success | Contacts per episode | Goal distance |",
               "|---|---|---:|---:|---:|"]
    for label, _ in policies:
        for engine in ("fast", "mujoco"):
            rows = [row for row in records if row["policy"] == label and row["engine"] == engine]
            details.append(f'| {label} | {engine} | {mean(r["success"] for r in rows):.0%} | '
                           f'{mean(r["contacts"] for r in rows):.2f} | {mean(r["goal_distance"] for r in rows):.2f} |')
    details.extend(("", "Each policy and engine used two seeds in each of five families. Policy weights were frozen. "
                    "The independent wheel acceleration and braking traces are in [results.json](results.json)."))
    if sample:
        (output / "warehouse.xml").write_text(model_source(sample.world), encoding="utf-8")
        try:
            from PIL import Image
            with mujoco.Renderer(sample.model, height=590, width=920) as renderer:
                camera = mujoco.MjvCamera()
                camera.lookat[:] = (7, 5, .1)
                camera.distance, camera.azimuth, camera.elevation = 16.7, 90, -66
                renderer.update_scene(sample.data, camera)
                Image.fromarray(renderer.render()).save(output / "mujoco-preview.png")
            details.extend(("", "[3D preview](mujoco-preview.png)"))
        except (RuntimeError, ValueError, ImportError) as error:
            details.extend(("", f"Off-screen image unavailable ({type(error).__name__})."))
    (output / "REPORT.md").write_text("\n".join(details) + "\n", encoding="utf-8")
    print(f"Verified {len(records)} closed-loop simulator episodes and two drivetrain assays.", flush=True)
    if show and sample:
        from mujoco import viewer
        viewer.launch(sample.model, sample.data)
