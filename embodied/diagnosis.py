"""Three tests of the MuJoCo loss with frozen policies: robot speed, stoppable skills, other environments.

See DIAGNOSIS.md for the protocol.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from . import physics
from .crosscheck import ENGINES, MAPS, digest as crosscheck_digest, maps_for, restore
from .environment import CONTROLS, FEATURES, STEP_TIME, NavigationEnv, assay_mobility, clamp
from .final import MAIN_SEEDS, SETTINGS, verdict
from .learning import PRIMITIVES
from .lifetime import seeds_for
from .mechanism import FIELDS, ROOT, interval
from .physics import PhysicsEnv, reactive
from .retest import CELLS as RETEST_CELLS, CHECK_SEEDS, explanation, saved_original
from .tuning import DEVELOPMENT_SEEDS, label, prepare
from .worlds import LIFETIME

FRONT = FEATURES.index("ray_3")
STOP_BELOW = 0.24  # The hand-written controller turns away below this front reading.
SLOW_GAIN, QUICK_ACCELERATION = 1.19, 3.46  # Set on calibration maps so that mobility readings agree.
OTHERS = LIFETIME[1:]
OTHER_MAPS = 20
CELLS = {cell: value for cell, value in RETEST_CELLS.items() if not cell.startswith("unused")}
SKILLED = {cell: value for cell, value in CELLS.items() if value[1]}
RECORDED = (*FIELDS[1:], "skill_steps", "skill_contacts", "stops")


def training_motion(env, throttle):
    """Target speed and largest speed change per step in the training simulator."""
    world = env.world
    traction, _ = world.terrain(env.point, env.elapsed)
    grip = clamp(traction * sqrt(world.gravity), 0.12, 1.0)
    health = clamp(1.0 - world.wear - env.damage, 0.22, 1.0)
    limit = (3.9 if throttle == 0 else 2.7) * grip / (1.0 + world.payload) * STEP_TIME
    return throttle * 2.10 * health / (1 + 0.27 * world.payload), limit


def physical_health(env):
    return max(0.30, 1.0 - env.world.wear - env.damage)


class SlowedPhysics(PhysicsEnv):
    """MuJoCo, with forward and reverse commands ramped as slowly as in the training simulator."""

    def step(self, action):
        throttle, turn = CONTROLS[action]
        target, limit = training_motion(self, throttle)
        limit *= SLOW_GAIN
        speed = self.speed + clamp(target - self.speed, -limit, limit)
        with patch.object(physics, "CONTROLS", {action: (speed / (2.08 * physical_health(self)), turn)}):
            return super().step(action)


class QuickenedNavigation(NavigationEnv):
    """The training simulator, with MuJoCo's top speed and a matching acceleration."""

    def step(self, action):
        throttle, _ = CONTROLS[action]
        target, limit = training_motion(self, throttle)
        change = QUICK_ACCELERATION * STEP_TIME
        speed = self.speed + clamp(2.08 * throttle * physical_health(self) - self.speed, -change, change)
        # The parent moves the speed toward its own target by at most limit, which lands exactly on the new speed.
        self.speed = speed + limit if speed > target else speed - limit if speed < target else speed
        return super().step(action)


def never(obs):
    return False


def front_close(obs):
    """Close obstacle ahead, or no reading."""
    return bool(obs[FRONT] < STOP_BELOW)


def always(obs):
    return True


# Part, then condition to (engine, rule that ends a skill early, cells). Every warehouse part uses the MuJoCo study's maps.
WAREHOUSE = {
    "speed": {"slowed": (SlowedPhysics, never, CELLS), "quickened": (QuickenedNavigation, never, CELLS)},
    "stopping": {f"{name}_{engine}": (ENGINES[engine], rule, SKILLED)
                 for name, rule in (("front", front_close), ("every", always)) for engine in ENGINES},
}
PARTS = (*WAREHOUSE, "environments")


def drive(engine, family, seed, hint, agent=None, skills=True, stop=never):
    """One attempt. With the never rule this matches Learner.episode and physics.rollout step for step."""
    env = engine(family)
    obs, _ = env.reset(seed=seed, options=None if hint is None else {"mobility_hint": hint})
    calls = skill_steps = skill_contacts = stops = 0
    while not (env.terminated or env.truncated):
        action = reactive(obs) if agent is None else agent.choose(obs, primitives_only=not skills)
        if action < PRIMITIVES:
            obs = env.step(action)[0]
            continue
        sequence, before = agent.skills[action - PRIMITIVES].actions, env.contacts
        calls += 1
        for position, primitive in enumerate(sequence, 1):
            obs = env.step(primitive)[0]
            skill_steps += 1
            if env.terminated or env.truncated:
                break
            if position < len(sequence) and stop(obs):
                stops += 1
                break
        skill_contacts += env.contacts - before
    values = (env.success, env.contacts, calls, env.ticks, skill_steps, skill_contacts, stops)
    return dict(zip(RECORDED, map(int, values)))


def columns(rows):
    return {field: [row[field] for row in rows] for field in RECORDED}


def other_maps(seed, family):
    return seeds_for(seed, family, "family-test", OTHER_MAPS)


def test(seed, source, part):
    agents = {cell: restore(source, seed, key) for cell, (key, _) in CELLS.items()}
    hint = agents["primitive_1x_2u"][1]

    def cells(engine, family, maps, reading, stop, chosen):
        return {cell: columns([drive(engine, family, m, reading, agents[cell][0], skills, stop) for m in maps])
                for cell, (_, skills) in chosen.items()}

    if part in WAREHOUSE:
        return {name: cells(engine, "warehouse", maps_for(seed), hint, stop, chosen)
                for name, (engine, stop, chosen) in WAREHOUSE[part].items()}
    results = {}
    for stage, family in enumerate(LIFETIME):
        reading = assay_mobility(family, seeds_for(seed, family, "assay", 1, stage).start)[0]
        if family == "warehouse":
            if reading != hint:
                raise ValueError(f"The saved reading for {seed} does not match its calibration")
            continue
        for name, engine in ENGINES.items():
            maps = other_maps(seed, family)
            results[f"{family}_{name}"] = cells(engine, family, maps, reading, never, CELLS) | {
                "reactive": columns([drive(engine, family, m, None) for m in maps])}
    return results


def run(seed, source, part, path):
    torch.set_num_threads(1)
    partial = path / f"{seed}_{part}.partial"
    partial.write_text(json.dumps({"seed": seed, "part": part, "tests": test(seed, source, part)},
                                  separators=(",", ":")), encoding="utf-8")
    partial.replace(path / f"{seed}_{part}.json")


def reproduces(seed, source, engine):
    """The new driver must match every saved field of the published records."""
    torch.set_num_threads(1)
    saved = saved_original(seed)[engine]
    for cell, (key, skills) in CELLS.items():
        agent, hint = restore(source, seed, key)
        rows = [{"scenario_seed": m} | drive(ENGINES[engine], "warehouse", m, hint, agent, skills) for m in maps_for(seed)]
        if [{f: row[f] for f in FIELDS} for row in rows] != saved[cell]:
            raise RuntimeError(f"Seed {seed} {cell} no longer reproduces its saved {engine} records")


def expected(part):
    """Condition to (cells, maps per seed) for one part."""
    if part in WAREHOUSE:
        return {name: (set(chosen), MAPS) for name, (_, _, chosen) in WAREHOUSE[part].items()}
    return {f"{family}_{engine}": ({*CELLS, "reactive"}, OTHER_MAPS) for family in OTHERS for engine in ENGINES}


def load(path, seeds):
    """One row per seed with success for every condition and cell, plus totals of every recorded field."""
    table, totals = [], {}
    for seed in seeds:
        original, row = saved_original(seed), {"seed": seed}
        for engine in ENGINES:
            for cell in CELLS:
                row[f"original_{engine}:{cell}"] = mean(r["success"] for r in original[engine][cell])
        for part in PARTS:
            record = json.loads((path / f"{seed}_{part}.json").read_text(encoding="utf-8"))
            wanted = expected(part)
            if (record["seed"], record["part"], set(record["tests"])) != (seed, part, set(wanted)):
                raise ValueError(f"Wrong record for {seed} {part}")
            for condition, (names, count) in wanted.items():
                if set(record["tests"][condition]) != names:
                    raise ValueError(f"Missing controllers for {seed} {condition}")
                for cell, data in record["tests"][condition].items():
                    if set(data) != set(RECORDED) or any(len(values) != count for values in data.values()):
                        raise ValueError(f"Incomplete record for {seed} {condition} {cell}")
                    if cell not in SKILLED and any(data["option_calls"]):
                        raise ValueError(f"Skill executed in {seed} {condition} {cell}")
                    row[f"{condition}:{cell}"] = mean(data["success"])
                    tally = totals.setdefault((condition, cell), dict.fromkeys(("attempts", "crashes", "timeouts", *RECORDED), 0))
                    for field in RECORDED:
                        tally[field] += sum(data[field])
                    tally["attempts"] += count
                    lost = [(c, s) for c, s, won in zip(data["contacts"], data["steps"], data["success"]) if not won]
                    tally["crashes"] += sum(c >= 12 for c, _ in lost)
                    tally["timeouts"] += sum(c < 12 and s >= 140 for c, s in lost)
        table.append(row)
    return table, totals


def induced(now, change):
    """Reading of the faster training robot: does speed alone make skills harmful there?"""
    if change[1] >= 0:
        return "No support" + (" (any contribution is at most small)" if "small" in verdict(*change).lower() else "")
    return "Produces the loss" if now[1] < 0 else "Reduces the benefit of skills"


def overall(slowed, quickened):
    if all(r == "Accounts for the loss" for r in slowed) and not any(r.startswith("No support") for r in quickened):
        return "Speed is the main cause of the skill loss"
    if any(r.startswith("Accounts") for r in slowed):
        return "Speed contributes to the skill loss"
    return "The speed explanation is not supported"


def report(path):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["development"] or manifest["seeds"] != list(MAIN_SEEDS):
        raise ValueError("The full main run is required")
    if not (path / "reproduced.json").exists():
        raise ValueError("The reproduction check has not passed")
    table, totals = load(path, MAIN_SEEDS)
    with (path / "seeds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    results = {"totals": {f"{condition}:{cell}": values for (condition, cell), values in totals.items()}}

    def column(condition, cell):
        return np.array([100 * row[f"{condition}:{cell}"] for row in table])

    def gap(left, right):
        return column(*left) - column(*right)

    def span(pair):
        return f"{pair[0]:+.1f} to {pair[1]:+.1f}"

    def cell(values):
        return f"{values.mean():+.1f} ({span(interval(values))})"

    def primary(key, values, level):
        wide = interval(values, level)
        results[key] = {"difference": values.mean(), "ci95": interval(values), "adjusted": wide,
                        "verdict": verdict(*wide)}
        return wide

    def secondary(key, values):
        results[key] = {"difference": values.mean(), "ci95": interval(values)}
        return cell(values)

    def skill_effect(condition, key):
        return gap((condition, key), (condition, f"{key}_off"))

    settings = [(setting[0], label("reuse", *setting), label("primitive", *setting)) for setting in SETTINGS]
    lines = ["# Why did skills fail in MuJoCo?", "",
             f"Frozen policies of the [final study](../final/REPORT.md) from {len(table)} training seeds. Three tests "
             "designed after the [MuJoCo comparison](../crosscheck/REPORT.md) and the [retest](../retest/REPORT.md). "
             "Differences are in percentage points of success. Simulation only.", "",
             "## 1. Robot speed", "",
             "The skill effect is the same discovery policies with skills on minus off.", "",
             "| Steps | Simulator | Original (95%) | Changed speed (95%) | Adjusted 99.375% | Change (95%) | "
             "Adjusted 99.375% | Reading |", "|---|---|---:|---:|---:|---:|---:|---|"]
    level, readings = 1 - 0.05 / 8, {}
    for condition, engine, title, judge in (("slowed", "mujoco", "MuJoCo, slowed", explanation),
                                            ("quickened", "fast", "Training simulator, quickened", induced)):
        for scale, key, _ in settings:
            before, after = skill_effect(f"original_{engine}", key), skill_effect(condition, key)
            now = primary(f"{condition}:skill effect@{scale}x", after, level)
            moved = primary(f"{condition}:change@{scale}x", after - before, level)
            reading = judge(now, moved)
            readings.setdefault(condition, []).append(reading)
            results[f"{condition}:reading@{scale}x"] = reading
            lines.append(f"| {scale}× | {title} | {cell(before)} | {cell(after)} | {span(now)} | {cell(after - before)} | "
                         f"{span(moved)} | {reading} |")
    results["speed:overall"] = overall(readings["slowed"], readings["quickened"])
    lines += ["", f"Overall reading: **{results['speed:overall']}.**", "",
              "Secondary, unadjusted 95% intervals.", "",
              "| Steps | Condition | Discovery − primitive, original | Discovery − primitive, changed speed | "
              "Primitive success | Discovery success | Skills-off success |", "|---|---|---:|---:|---:|---:|---:|"]
    for condition, engine in (("slowed", "mujoco"), ("quickened", "fast")):
        for scale, key, plain in settings:
            before = gap((f"original_{engine}", key), (f"original_{engine}", plain))
            after = secondary(f"{condition}:discovery gap@{scale}x", gap((condition, key), (condition, plain)))
            rates = " | ".join(f"{column(condition, name).mean():.1f}%" for name in (plain, key, f"{key}_off"))
            lines.append(f"| {scale}× | {condition} | {cell(before)} | {after} | {rates} |")

    level = 1 - 0.05 / 4
    lines += ["", "## 2. Skills that can stop early", "",
              "Skills end when the front range reading falls below the hand-written controller's threshold.", "",
              "| Steps | Stoppable − full skills, MuJoCo (95%) | Adjusted 98.75% | Stoppable − no skills, MuJoCo (95%) | "
              "Adjusted 98.75% | Reading |", "|---|---:|---:|---:|---:|---|"]
    for scale, key, _ in settings:
        change = gap(("front_mujoco", key), ("original_mujoco", key))
        value = gap(("front_mujoco", key), ("original_mujoco", f"{key}_off"))
        moved, now = (primary(f"front:{name}@{scale}x", v, level) for name, v in (("change", change), ("effect", value)))
        reading = explanation(now, moved).replace("Accounts for", "Repairs")
        results[f"front:reading@{scale}x"] = reading
        lines.append(f"| {scale}× | {cell(change)} | {span(moved)} | {cell(value)} | {span(now)} | {reading} |")
    lines += ["", "Secondary, unadjusted 95% intervals.", "",
              "| Steps | Rule | Simulator | Minus full skills | Minus no skills | Minus primitive | Skills ended early |",
              "|---|---|---|---:|---:|---:|---:|"]
    for rule in ("front", "every"):
        for engine in ENGINES:
            for scale, key, plain in settings:
                name, base = f"{rule}_{engine}", f"original_{engine}"
                cells = [secondary(f"{name}:minus {title}@{scale}x", gap((name, key), (base, other)))
                         for title, other in (("full", key), ("off", f"{key}_off"), ("primitive", plain))]
                count = totals[name, key]
                lines.append(f"| {scale}× | {rule} | {engine} | {' | '.join(cells)} | "
                             f"{count['stops'] / max(1, count['option_calls']):.0%} |")

    lines += ["", "## 3. Five other environments", "",
              f"{OTHER_MAPS} new maps per seed in each environment. The mean weights the five equally.", "",
              "| Steps | Simulator | Discovery − primitive (95%) | Adjusted 98.75% | Verdict | Skills on − off (95%) |",
              "|---|---|---:|---:|---|---:|"]
    for engine in ENGINES:
        for scale, key, plain in settings:
            pooled = np.mean([gap((f"{f}_{engine}", key), (f"{f}_{engine}", plain)) for f in OTHERS], axis=0)
            effect = np.mean([skill_effect(f"{f}_{engine}", key) for f in OTHERS], axis=0)
            wide = primary(f"environments_{engine}:discovery gap@{scale}x", pooled, level)
            lines.append(f"| {scale}× | {engine} | {cell(pooled)} | {span(wide)} | {verdict(*wide)} | "
                         f"{secondary(f'environments_{engine}:skill effect@{scale}x', effect)} |")
    lines += ["", "Secondary, unadjusted 95% intervals.", "",
              "| Environment | Simulator | Steps | Primitive | Discovery | Hand-written | Discovery − primitive | "
              "Skills on − off |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for family in OTHERS:
        for engine in ENGINES:
            for scale, key, plain in settings:
                name = f"{family}_{engine}"
                rates = " | ".join(f"{column(name, c).mean():.1f}%" for c in (plain, key, "reactive"))
                lines.append(f"| {family} | {engine} | {scale}× | {rates} | "
                             f"{secondary(f'{name}:discovery gap@{scale}x', gap((name, key), (name, plain)))} | "
                             f"{secondary(f'{name}:skill effect@{scale}x', skill_effect(name, key))} |")
    lines += ["", "Intervals resample whole training seeds 20,000 times. The original warehouse condition was rerun for "
              f"{len(CHECK_SEEDS)} seeds and matched every saved field. Unresolved is not evidence of no effect.", "",
              "[Protocol](../../DIAGNOSIS.md) · [Seed table](seeds.csv) · [Contrasts](contrasts.json) · "
              "[Manifest](manifest.json)", ""]
    (path / "contrasts.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (path / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def digest(source, seeds):
    files = [ROOT / "DIAGNOSIS.md", ROOT / "embodied/diagnosis.py", ROOT / "embodied/retest.py"]
    return {f.name: sha256(f.read_bytes()).hexdigest() for f in files} | crosscheck_digest(source, seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        report(args.path)
        return
    seeds = DEVELOPMENT_SEEDS if args.development else MAIN_SEEDS
    source = ROOT / ("results/final-dev" if args.development else "results/final")
    before = digest(source, seeds)
    prepare(args.path, {"seeds": seeds, "development": args.development, "source": source.name, "maps": MAPS,
                        "other_maps": OTHER_MAPS, "parts": {part: list(expected(part)) for part in PARTS},
                        "cells": CELLS, "slow_gain": SLOW_GAIN, "quick_acceleration": QUICK_ACCELERATION,
                        "stop_below": STOP_BELOW, "check_seeds": CHECK_SEEDS, "torch": str(torch.__version__),
                        "numpy": np.__version__, "mujoco": mujoco.__version__, "sha256_before_run": before})
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if not args.development and not (args.path / "reproduced.json").exists():
            for job in [pool.submit(reproduces, seed, source, engine) for seed in CHECK_SEEDS for engine in ENGINES]:
                job.result()
            (args.path / "reproduced.json").write_text(json.dumps({"seeds": CHECK_SEEDS, "engines": list(ENGINES),
                                                                   "cells": list(CELLS)}), encoding="utf-8")
            print(f"Original records reproduced in {perf_counter() - start:.0f}s", flush=True)
        jobs = [pool.submit(run, seed, source, part, args.path) for part in PARTS for seed in seeds
                if not (args.path / f"{seed}_{part}.json").exists()]
        for done, job in enumerate(as_completed(jobs), 1):
            job.result()
            if done % 50 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} records in {perf_counter() - start:.0f}s", flush=True)
    if digest(source, seeds) != before:
        raise RuntimeError("Protocol, code or checkpoints changed during the run")
    if not args.development:
        report(args.path)


if __name__ == "__main__":
    main()
