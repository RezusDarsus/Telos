"""Discovery against two given forward repeats, on new training seeds. See REPEAT.md."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from . import tuning
from .crosscheck import ENGINES, MAPS, maps_for, restore
from .diagnosis import RECORDED, columns, drive
from .environment import ACTION_NAMES
from .final import SETTINGS, verdict
from .learning import Skill
from .lifetime import LIFETIME
from .mechanism import FIELDS, ROOT, interval
from .tuning import DEVELOPMENT_SEEDS, Arm, ScheduledLearner, label, prepare

MAIN_SEEDS = tuple(range(1000, 1400))
CHECK_SEEDS = (600, 733, 866)
ARMS = {"primitive": Arm(search=False, execute=False), "reuse": Arm(), "given": Arm(search=False)}
FORWARD = ACTION_NAMES.index("forward")
# An empty context has distance zero from every state, so a given skill may start anywhere.
GIVEN = tuple(Skill((FORWARD,) * length, (), "given", "given", 0.0, 0) for length in (3, 5))
QUESTIONS = (("given", "reuse"), ("given", "primitive"), ("reuse", "primitive"))


class GivenLearner(ScheduledLearner):
    def __init__(self, seed, level):
        super().__init__(seed, level)
        self.skills = list(GIVEN)


def train(seed, name, scale, level, path):
    learner = GivenLearner if name == "given" else ScheduledLearner
    with patch.dict(tuning.ARMS, ARMS), patch.object(tuning, "ScheduledLearner", learner):
        return tuning.train_run(seed, name, scale, level, path)


def cells(name):
    """Test conditions of one learner: the suffix of each and whether skills may run."""
    return {"": False} if name == "primitive" else {"": True, "_off": False}


def test(seed, name, scale, level, path):
    agent, hint = restore(path, seed, label(name, scale, level))
    return {engine: {suffix: columns([drive(ENGINES[engine], "warehouse", m, hint, agent, skills) for m in maps_for(seed)])
                     for suffix, skills in cells(name).items()} for engine in ENGINES}


def write(path, record):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
    partial.replace(path)


def run(seed, name, scale, level, path):
    """Train and test one learner. The test record is written last, so its presence means the run finished."""
    torch.set_num_threads(1)
    stem = f"{seed}_{label(name, scale, level)}"
    if not (path / f"{stem}.json").exists():
        train(seed, name, scale, level, path)
    write(path / f"{stem}_tests.json", {"seed": seed, "arm": name, "tests": test(seed, name, scale, level, path)})


def hand_written(seed, path):
    write(path / f"{seed}_reactive_tests.json", {"seed": seed, "arm": "reactive", "tests": {
        name: {"": columns([drive(engine, "warehouse", m, None) for m in maps_for(seed)])} for name, engine in ENGINES.items()}})


def reproduces(seed, name, scale, level):
    """Retrain a final-study learner and compare it with its saved training record and its saved tests."""
    torch.set_num_threads(1)
    key = label(name, scale, level)
    with TemporaryDirectory() as folder:
        train(seed, name, scale, level, Path(folder))
        new, old = (json.loads((p / f"{seed}_{key}.json").read_text(encoding="utf-8"))
                    for p in (Path(folder), ROOT / "results/final"))
        tests = test(seed, name, scale, level, Path(folder))
    saved = json.loads((ROOT / f"results/crosscheck/{seed}.json").read_text(encoding="utf-8"))["tests"]
    same = {k: v for k, v in new.items() if k != "training_seconds"} == {
        k: v for k, v in old.items() if k != "training_seconds"}
    for engine in ENGINES:
        rows = saved[engine][key]
        same &= [r["scenario_seed"] for r in rows] == list(maps_for(seed))
        same &= all(tests[engine][""][f] == [int(r[f]) for r in rows] for f in FIELDS[1:])
    if not same:
        raise RuntimeError(f"Seed {seed} {key} no longer reproduces its saved records")


def load(path, seeds):
    """One row per seed with success for every condition, totals of every recorded field, and the skills found."""
    table, totals, found = [], {}, {}
    for seed in seeds:
        row = {"seed": seed}
        for key, name, setting in [("reactive", "reactive", None)] + [
                (label(name, *setting), name, setting) for setting in SETTINGS for name in ARMS]:
            record = json.loads((path / f"{seed}_{key}_tests.json").read_text(encoding="utf-8"))
            wanted = {""} if name == "reactive" else set(cells(name))
            if (record["seed"], record["arm"], set(record["tests"])) != (seed, name, set(ENGINES)):
                raise ValueError(f"Wrong record for {seed} {key}")
            for engine, conditions in record["tests"].items():
                if set(conditions) != wanted:
                    raise ValueError(f"Missing conditions for {seed} {key}")
                for suffix, data in conditions.items():
                    if set(data) != set(RECORDED) or any(len(values) != MAPS for values in data.values()):
                        raise ValueError(f"Incomplete record for {seed} {key}")
                    if (name in ("primitive", "reactive") or suffix) and any(data["option_calls"]):
                        raise ValueError(f"Skill executed in {seed} {key}{suffix}")
                    column = f"{engine}:{key}{suffix}"
                    row[column] = mean(data["success"])
                    tally = totals.setdefault(column, dict.fromkeys(("attempts", *RECORDED), 0))
                    tally["attempts"] += MAPS
                    for field in RECORDED:
                        tally[field] += sum(data[field])
            if setting:
                training = json.loads((path / f"{seed}_{key}.json").read_text(encoding="utf-8"))
                with patch.dict(tuning.ARMS, ARMS):
                    tuning.check(training, seed, name, *setting)
                if name == "reuse":
                    skills = [tuple(s["proposal"]["candidate"]["actions"]) for s in training["stages"]
                              if s["proposal"].get("accepted")]
                    found.setdefault(key, []).append(skills)
        table.append(row)
    return table, totals, found


def reading(low, high):
    """The planned readings for given minus discovered skills."""
    if high < 0:
        return "Discovery is worth more than given repeats"
    if low > 0:
        return "Given repeats are worth more than discovery"
    return "No more than a small difference" if "small" in verdict(low, high).lower() else "Unresolved"


def repeated(engine, low, high):
    return high < 0 if engine == "mujoco" else "small" in verdict(low, high).lower()


def report(path):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["development"] or manifest["seeds"] != list(MAIN_SEEDS):
        raise ValueError("The full main run is required")
    if not (path / "reproduced.json").exists():
        raise ValueError("The reproduction check has not passed")
    table, totals, found = load(path, MAIN_SEEDS)
    with (path / "seeds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    def column(name):
        return np.array([100 * row[name] for row in table])

    def span(pair):
        return f"{pair[0]:+.1f} to {pair[1]:+.1f}"

    results, wide_level = {"totals": totals}, 1 - 0.05 / 4
    lines = ["# Does the search find more than repeated forward motion?", "",
             f"{len(table)} new training seeds and {MAPS} warehouse maps per seed, the same maps in both simulators. "
             "Differences are in percentage points of success. Simulation only.", "",
             "| Controller | Steps | Training simulator | MuJoCo | Steps inside skills, MuJoCo |", "|---|---|---:|---:|---:|"]
    for name in ARMS:
        for setting in SETTINGS:
            key = label(name, *setting)
            count = totals[f"mujoco:{key}"]
            lines.append(f"| {name} | {setting[0]}× | {column(f'fast:{key}').mean():.1f}% | "
                         f"{column(f'mujoco:{key}').mean():.1f}% | {count['skill_steps'] / count['steps']:.0%} |")
    lines.append(f"| reactive | — | {column('fast:reactive').mean():.1f}% | {column('mujoco:reactive').mean():.1f}% | — |")
    lines += ["", "## Planned contrasts", "",
              "| Contrast | Simulator | Steps | Difference | 95% interval | Adjusted 98.75% | Reading |",
              "|---|---|---|---:|---:|---:|---|"]
    for left, right in QUESTIONS:
        for engine in ENGINES:
            for setting in SETTINGS:
                values = column(f"{engine}:{label(left, *setting)}") - column(f"{engine}:{label(right, *setting)}")
                plain, wide = interval(values), interval(values, wide_level)
                words = verdict(*wide)
                if (left, right) == QUESTIONS[0]:
                    words = reading(*wide)
                elif (left, right) == QUESTIONS[2]:
                    words += ". Repeated" if repeated(engine, *wide) else ". Not repeated"
                results[f"{left}-{right}:{engine}@{setting[0]}x"] = {
                    "difference": values.mean(), "ci95": plain, "adjusted": wide, "reading": words}
                lines.append(f"| {left} − {right} | {engine} | {setting[0]}× | {values.mean():+.1f} | {span(plain)} | "
                             f"{span(wide)} | {words} |")
    lines += ["", "## Skills on minus off, same policies", "", "Secondary, unadjusted 95% intervals.", "",
              "| Policies | Simulator | Steps | Difference |", "|---|---|---|---:|"]
    for name in ("reuse", "given"):
        for engine in ENGINES:
            for setting in SETTINGS:
                key = f"{engine}:{label(name, *setting)}"
                values = column(key) - column(f"{key}_off")
                results[f"{name} on-off:{engine}@{setting[0]}x"] = {"difference": values.mean(), "ci95": interval(values)}
                lines.append(f"| {name} | {engine} | {setting[0]}× | {values.mean():+.1f} ({span(interval(values))}) |")
    lines += ["", "## What discovery found", "", "| Steps | Skills accepted | Only forward | Most common |", "|---|---:|---:|---|"]
    for setting in SETTINGS:
        skills = [s for learner in found[label("reuse", *setting)] for s in learner]
        forward = sum(set(s) == {FORWARD} for s in skills)
        common = ", ".join(f"{' '.join(ACTION_NAMES[a] for a in s)} ({n})" for s, n in Counter(skills).most_common(3))
        results[f"skills@{setting[0]}x"] = {"accepted": len(skills), "forward": forward}
        lines.append(f"| {setting[0]}× | {len(skills)} | {forward / len(skills):.0%} | {common} |")
    lines += ["", "Intervals resample whole training seeds 20,000 times. Unresolved is not evidence of no effect.", "",
              "[Protocol](../../REPEAT.md) · [Seed table](seeds.csv) · [Contrasts](contrasts.json) · "
              "[Manifest](manifest.json)", ""]
    (path / "contrasts.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (path / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def digest():
    names = ["REPEAT.md", "FINAL.md", "TUNING.md"] + [f"embodied/{m}.py" for m in (
        "repeat", "diagnosis", "retest", "crosscheck", "final", "tuning", "mechanism", "matched", "learning", "lifetime",
        "environment", "worlds", "physics")]
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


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
    before = digest()
    prepare(args.path, {"seeds": seeds, "development": args.development, "arms": {k: asdict(v) for k, v in ARMS.items()},
                        "given": [asdict(s) for s in GIVEN], "settings": SETTINGS, "families": LIFETIME, "maps": MAPS,
                        "check_seeds": CHECK_SEEDS, "torch": str(torch.__version__), "numpy": np.__version__,
                        "mujoco": mujoco.__version__, "sha256_before_run": before})
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if not args.development and not (args.path / "reproduced.json").exists():
            for job in [pool.submit(reproduces, seed, name, *setting) for setting in reversed(SETTINGS)
                        for seed in CHECK_SEEDS for name in ("primitive", "reuse")]:
                job.result()
            (args.path / "reproduced.json").write_text(json.dumps({"seeds": CHECK_SEEDS}), encoding="utf-8")
            print(f"Original learners reproduced in {perf_counter() - start:.0f}s", flush=True)
        # Longest runs go first so that workers finish together.
        runs = [(seed, name, *setting) for setting in reversed(SETTINGS) for seed in seeds for name in ARMS]
        jobs = [pool.submit(run, *r, args.path) for r in runs
                if not (args.path / f"{r[0]}_{label(*r[1:])}_tests.json").exists()]
        jobs += [pool.submit(hand_written, seed, args.path) for seed in seeds
                 if not (args.path / f"{seed}_reactive_tests.json").exists()]
        for done, job in enumerate(as_completed(jobs), 1):
            job.result()
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} runs in {perf_counter() - start:.0f}s", flush=True)
    if digest() != before:
        raise RuntimeError("Protocol or code changed during the run")
    if not args.development:
        report(args.path)


if __name__ == "__main__":
    main()
