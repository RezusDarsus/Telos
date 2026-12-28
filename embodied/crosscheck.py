"""Run every final-study policy in MuJoCo on new shared maps. See CROSSCHECK.md."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from . import learning
from .environment import NavigationEnv
from .final import ARMS, MAIN_SEEDS, PRIMARY, SETTINGS, verdict
from .learning import Learner, Skill
from .lifetime import evaluate, seeds_for
from .mechanism import FIELDS, ROOT, interval
from .physics import PhysicsEnv, rollout
from .tuning import DEVELOPMENT_SEEDS, label, prepare

MAPS = 50
ENGINES = {"fast": NavigationEnv, "mujoco": PhysicsEnv}
POLICIES = {label(name, *setting): name for setting in SETTINGS for name in ARMS}


def maps_for(seed):
    return seeds_for(seed, "warehouse", "family-test", MAPS)


def restore(path, seed, key):
    data = torch.load(path / f"{seed}_{key}.pt", map_location="cpu", weights_only=True)
    if (data["seed"], label(data["arm"], data["scale"], data["level"])) != (seed, key):
        raise ValueError(f"Wrong checkpoint for {seed} {key}")
    agent = Learner(0)
    agent.net.load_state_dict(data["network"])
    agent.skills = [Skill(**skill) for skill in data["skills"]]
    agent.blocked = set(data["blocked"])
    return agent, data["warehouse_hint"]


def reactive_rows(engine, seeds):
    for seed in seeds:
        env = engine("warehouse")
        env.validation_seed = seed
        yield rollout(env)[0] | {"scenario_seed": seed}


def seed_run(seed, source, path):
    """Test one training seed's controllers. The record appears only once complete."""
    torch.set_num_threads(1)
    record = {"seed": seed, "tests": {}}
    for engine_name, engine in ENGINES.items():
        tests = {"reactive": reactive_rows(engine, maps_for(seed))}
        for key, name in POLICIES.items():
            agent, hint = restore(source, seed, key)
            with patch.object(learning, "NavigationEnv", engine):
                tests[key] = evaluate(agent, "warehouse", maps_for(seed), hint, primitive_only=not ARMS[name].execute)
        record["tests"][engine_name] = {key: [{k: row[k] for k in FIELDS} for row in rows]
                                        for key, rows in tests.items()}
    partial = path / f"{seed}.partial"
    partial.write_text(json.dumps(record), encoding="utf-8")
    partial.replace(path / f"{seed}.json")


def load(path, seeds):
    """Return per-seed means plus the count of outcomes that differ between engines."""
    table, split = [], {key: [0, 0] for key in ("reactive", *POLICIES)}
    for seed in seeds:
        record = json.loads((path / f"{seed}.json").read_text(encoding="utf-8"))
        if record["seed"] != seed or set(record["tests"]) != set(ENGINES):
            raise ValueError(f"Wrong record for {seed}")
        row = {"seed": seed}
        for engine, tests in record["tests"].items():
            if set(tests) != set(split):
                raise ValueError(f"Missing controllers for {seed} {engine}")
            for key, rows in tests.items():
                if [r["scenario_seed"] for r in rows] != list(maps_for(seed)):
                    raise ValueError(f"Wrong maps for {seed} {engine} {key}")
                if key == "reactive" or not ARMS[POLICIES[key]].execute:
                    if any(r["option_calls"] for r in rows):
                        raise ValueError(f"Skill executed in {seed} {engine} {key}")
                for field in ("success", "contacts", "option_calls"):
                    row[f"{engine}_{key}_{field}"] = mean(r[field] for r in rows)
        for key, counts in split.items():
            for fast, physical in zip(record["tests"]["fast"][key], record["tests"]["mujoco"][key]):
                counts[0] += fast["success"] and not physical["success"]
                counts[1] += physical["success"] and not fast["success"]
        table.append(row)
    return table, split


def report(path):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["development"] or manifest["seeds"] != list(MAIN_SEEDS):
        raise ValueError("The full main run is required")
    table, split = load(path, MAIN_SEEDS)
    with (path / "seeds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    def average(key):
        return mean(row[key] for row in table)

    def difference(engine, left, right):
        return [100 * (row[f"{engine}_{left}_success"] - row[f"{engine}_{right}_success"]) for row in table]

    total = len(table) * MAPS
    lines = ["# Does the final result survive different physics?", "",
             f"All {len(table) * len(POLICIES):,} frozen policies from the [final study](../final/REPORT.md) and the "
             f"hand-written controller, on {MAPS} new warehouse maps per training seed in both simulators. MuJoCo is a "
             "second simulator, not a robot.", "",
             "| Controller | Success, training simulator | Success, MuJoCo | Contacts, training simulator | "
             "Contacts, MuJoCo | Only training simulator reached goal | Only MuJoCo reached goal |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key, (lost, gained) in split.items():
        name = key if key == "reactive" else "{0} at {1}".format(*key.split("_")).replace("x", "×")
        lines.append(f"| {name} | {average(f'fast_{key}_success'):.1%} | {average(f'mujoco_{key}_success'):.1%} | "
                     f"{average(f'fast_{key}_contacts'):.2f} | {average(f'mujoco_{key}_contacts'):.2f} | "
                     f"{lost / total:.1%} | {gained / total:.1%} |")
    results, level = {}, 1 - 0.05 / (len(PRIMARY) * len(SETTINGS))
    lines += ["", "## Primary contrasts", "",
              "| Steps | Contrast | Training simulator (95%) | MuJoCo (95%) | MuJoCo adjusted 98.75% | "
              "Training simulator reading | MuJoCo reading | Change (95%) | Carries over |",
              "|---|---|---:|---:|---:|---|---|---:|---|"]
    for left, right in PRIMARY:
        for setting in SETTINGS:
            fast, physical = (difference(engine, label(left, *setting), label(right, *setting)) for engine in ENGINES)
            change = [b - a for a, b in zip(fast, physical)]
            wide = interval(physical, level)
            readings = verdict(*interval(fast, level)), verdict(*wide)
            carries = readings[0] == readings[1] and mean(fast) * mean(physical) > 0
            cells = [f"{mean(v):+.1f} ({interval(v)[0]:+.1f} to {interval(v)[1]:+.1f})" for v in (fast, physical, change)]
            results[f"{left}-{right}@{setting[0]}x"] = {
                "fast": mean(fast), "fast_ci95": interval(fast), "mujoco": mean(physical),
                "mujoco_ci95": interval(physical), "mujoco_adjusted": wide, "change": mean(change),
                "change_ci95": interval(change), "readings": readings, "carries_over": carries}
            lines.append(f"| {setting[0]}× | {left} − {right} | {cells[0]} | {cells[1]} | {wide[0]:+.1f} to {wide[1]:+.1f} | "
                         f"{readings[0]} | {readings[1]} | {cells[2]} | {'Yes' if carries else 'No'} |")
    lines += ["", "Differences are in percentage points. Intervals resample whole training seeds 20,000 times. The "
              "engines share maps, range sensing, the goal bearing and battery rules. Unresolved is not evidence of no "
              "effect.", "", "[Protocol](../../CROSSCHECK.md) · [Seed table](seeds.csv) · [Contrasts](contrasts.json) · "
              "[Manifest](manifest.json)", ""]
    (path / "contrasts.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (path / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def digest(source, seeds):
    files = [ROOT / "CROSSCHECK.md"] + [ROOT / f"embodied/{m}.py" for m in (
        "crosscheck", "final", "tuning", "mechanism", "learning", "lifetime", "environment", "worlds", "physics")]
    weights = sha256()
    for seed in seeds:
        for key in POLICIES:
            weights.update((source / f"{seed}_{key}.pt").read_bytes())
    return {f.name: sha256(f.read_bytes()).hexdigest() for f in files} | {"checkpoints": weights.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        report(args.path)
        return
    seeds = DEVELOPMENT_SEEDS if args.development else MAIN_SEEDS
    source = args.source or ROOT / ("results/final-dev" if args.development else "results/final")
    if not args.development and not (source / "REPORT.md").exists():
        raise ValueError("The final study has not passed its checks yet")
    manifest = {"seeds": seeds, "development": args.development, "source": source.name, "maps": MAPS,
                "policies": POLICIES, "engines": list(ENGINES), "torch": str(torch.__version__),
                "numpy": np.__version__, "mujoco": mujoco.__version__, "sha256_before_run": digest(source, seeds)}
    prepare(args.path, manifest)
    waiting = [seed for seed in seeds if not (args.path / f"{seed}.json").exists()]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(seed_run, seed, source, args.path) for seed in waiting]
        for done, job in enumerate(as_completed(jobs), 1):
            job.result()
            if done % 25 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} seeds in {perf_counter() - start:.0f}s", flush=True)
    if digest(source, seeds) != manifest["sha256_before_run"]:
        raise RuntimeError("Protocol, code or checkpoints changed during the run")
    if not args.development:
        report(args.path)


if __name__ == "__main__":
    main()
