"""Retest frozen policies with the mobility reading measured in the engine they run in. See RETEST.md."""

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

from . import environment, learning
from .crosscheck import ENGINES, MAPS, POLICIES, maps_for, restore
from .crosscheck import digest as crosscheck_digest
from .environment import FEATURES, NavigationEnv, assay_mobility
from .final import ARMS, MAIN_SEEDS, SETTINGS, verdict
from .lifetime import evaluate, seeds_for
from .mechanism import FIELDS, ROOT, interval
from .physics import PhysicsEnv
from .tuning import DEVELOPMENT_SEEDS, label, prepare

HINT = FEATURES.index("mobility_hint")
CHECK_SEEDS = MAIN_SEEDS[::20]
# Cell name to (checkpoint, skills enabled).
CELLS = {key: (key, ARMS[name].execute) for key, name in POLICIES.items()}
CELLS |= {f"{key}_off": (key, False) for key, name in POLICIES.items() if name == "reuse"}
GAPS = {"discovery gap": ("reuse", "primitive", ""), "skill effect": ("reuse", "reuse", "_off")}


class UncappedEnv(PhysicsEnv):
    """MuJoCo with the reading scaled as in training but no longer limited to the trained input range."""

    def observe(self):
        obs = super().observe()
        obs[HINT] = self.mobility_hint / 2
        return obs


# Condition to (engine, whether it uses the reading measured in MuJoCo). Primary condition first.
CONDITIONS = {"corrected": (PhysicsEnv, True), "swapped": (NavigationEnv, True), "uncapped": (UncappedEnv, True)}
ORIGINAL = {f"original_{name}": (engine, False) for name, engine in ENGINES.items()}


def measured_hint(seed, engine):
    """Repeat the training-time warehouse calibration in the given engine."""
    with patch.object(environment, "NavigationEnv", engine):
        return assay_mobility("warehouse", seeds_for(seed, "warehouse", "assay", 1, 0).start)[0]


def test_cells(seed, source, condition):
    engine, remeasure = (CONDITIONS | ORIGINAL)[condition]
    corrected, tests, hints = measured_hint(seed, PhysicsEnv), {}, set()
    for cell, (key, skills) in CELLS.items():
        agent, stored = restore(source, seed, key)
        hints.add(stored)
        with patch.object(learning, "NavigationEnv", engine):
            rows = evaluate(agent, "warehouse", maps_for(seed), corrected if remeasure else stored,
                            primitive_only=not skills)
        tests[cell] = [{k: row[k] for k in FIELDS} for row in rows]
    if hints != {measured_hint(seed, NavigationEnv)}:
        raise ValueError(f"The saved reading for {seed} does not match its calibration")
    return {"seed": seed, "condition": condition, "hints": {"training": hints.pop(), "mujoco": corrected},
            "tests": tests}


def run(seed, source, condition, path):
    torch.set_num_threads(1)
    partial = path / f"{seed}_{condition}.partial"
    partial.write_text(json.dumps(test_cells(seed, source, condition)), encoding="utf-8")
    partial.replace(path / f"{seed}_{condition}.json")


def saved_original(seed):
    """The published records of the original condition, keyed by engine and cell."""
    paired, masked = (json.loads((ROOT / f"results/{folder}/{seed}.json").read_text(encoding="utf-8"))["tests"]
                      for folder in ("crosscheck", "masked-transfer"))
    return {engine: {cell: masked[f"{engine}_{key}"] if cell.endswith("_off") else paired[engine][key]
                     for cell, (key, _) in CELLS.items()} for engine in ENGINES}


def reproduces(seed, source, name):
    torch.set_num_threads(1)
    if test_cells(seed, source, f"original_{name}")["tests"] != saved_original(seed)[name]:
        raise RuntimeError(f"Seed {seed} no longer reproduces its saved {name} records")


def load(path, seeds):
    """Return one row per seed holding success for every condition and cell, after checking each record."""
    table, flips = [], {}
    for seed in seeds:
        original, row = saved_original(seed), {"seed": seed}
        columns = {f"original_{engine}": cells for engine, cells in original.items()}
        for condition in CONDITIONS:
            record = json.loads((path / f"{seed}_{condition}.json").read_text(encoding="utf-8"))
            if (record["seed"], record["condition"], set(record["tests"])) != (seed, condition, set(CELLS)):
                raise ValueError(f"Wrong record for {seed} {condition}")
            columns[condition] = record["tests"]
            row |= {f"hint_{k}": v for k, v in record["hints"].items()}
        for condition, cells in columns.items():
            for cell, rows in cells.items():
                if [r["scenario_seed"] for r in rows] != list(maps_for(seed)):
                    raise ValueError(f"Wrong maps for {seed} {condition} {cell}")
                if not CELLS[cell][1] and any(r["option_calls"] for r in rows):
                    raise ValueError(f"Skill executed in {seed} {condition} {cell}")
                row[f"{condition}_{cell}"] = mean(r["success"] for r in rows)
                row[f"{condition}_{cell}_calls"] = mean(r["option_calls"] for r in rows)
        for condition in CONDITIONS:
            base = columns["original_fast" if condition == "swapped" else "original_mujoco"]
            for cell in CELLS:
                flips.setdefault((condition, cell), []).append(
                    mean(a["success"] != b["success"] for a, b in zip(columns[condition][cell], base[cell])))
        table.append(row)
    return table, {key: mean(values) for key, values in flips.items()}


def explanation(corrected, change):
    """Apply the protocol's decision table to two adjusted intervals."""
    if change[0] <= 0:
        return "No support" + (" (any contribution is at most small)" if "small" in verdict(*change).lower() else "")
    return "Accounts for part of the loss" if corrected[1] < 0 else "Accounts for the loss"


def report(path):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["development"] or manifest["seeds"] != list(MAIN_SEEDS):
        raise ValueError("The full main run is required")
    if not (path / "reproduced.json").exists():
        raise ValueError("The reproduction check has not passed")
    table, flips = load(path, MAIN_SEEDS)
    with (path / "seeds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    def column(key):
        return np.array([100 * row[key] for row in table])

    def cell(values, signed=True):
        low, high = interval(values)
        return (f"{np.mean(values):+.1f} ({low:+.1f} to {high:+.1f})" if signed
                else f"{np.mean(values):.1f}%")

    level, results = 1 - 0.05 / (2 * len(GAPS) * len(SETTINGS)), {}
    readings = [np.array([row[f"hint_{k}"] for row in table]) for k in ("training", "mujoco")]
    lines = ["# Did an outdated physics reading cause the MuJoCo loss?", "",
             f"All {len(table) * len(POLICIES):,} frozen policies of the [final study](../final/REPORT.md), retested on "
             f"the {MAPS} maps per seed of the [MuJoCo comparison](../crosscheck/REPORT.md). That comparison gave "
             "policies the mobility reading measured in the training simulator. Simulation only.", "",
             f"The warehouse reading averaged {readings[0].mean():.2f} in the training simulator and "
             f"{readings[1].mean():.2f} in MuJoCo. {np.mean(readings[1] > 2):.0%} of MuJoCo readings exceeded the 2.0 "
             f"cap, against {np.mean(readings[0] > 2):.0%} in the training simulator.", "",
             "## Primary results", "",
             "| Steps | Gap in MuJoCo | Original reading (95%) | Corrected (95%) | Corrected, adjusted 99.375% | "
             "Change (95%) | Change, adjusted 99.375% | Reading |", "|---|---|---:|---:|---:|---:|---:|---|"]

    def gap(condition, name, setting):
        left, right, suffix = GAPS[name]
        return (column(f"{condition}_{label(left, *setting)}")
                - column(f"{condition}_{label(right, *setting)}{suffix}"))

    for name in GAPS:
        for setting in SETTINGS:
            before, after = gap("original_mujoco", name, setting), gap("corrected", name, setting)
            change = after - before
            wide, moved = interval(after, level), interval(change, level)
            reading = explanation(wide, moved)
            results[f"{name}@{setting[0]}x"] = {
                "original": before.mean(), "original_ci95": interval(before),
                "corrected": after.mean(), "corrected_ci95": interval(after), "corrected_adjusted": wide,
                "change": change.mean(), "change_ci95": interval(change), "change_adjusted": moved,
                "corrected_verdict": verdict(*wide), "change_verdict": verdict(*moved), "reading": reading}
            lines.append(f"| {setting[0]}× | {name} | {cell(before)} | {cell(after)} | {wide[0]:+.1f} to {wide[1]:+.1f} "
                         f"| {cell(change)} | {moved[0]:+.1f} to {moved[1]:+.1f} | {reading} |")
    lines += ["", "The discovery gap is `reuse` minus `primitive`. The skill effect is the same `reuse` policies with "
              "skills on minus off.", "", "## What each reading did to each controller", "",
              "Success, then the change from the original reading with an unadjusted 95% interval, then the share of "
              "episodes whose outcome changed.", "",
              "| Controller | MuJoCo, original | Corrected | Uncapped | Training simulator, original | "
              "MuJoCo reading given in the training simulator |", "|---|---:|---:|---:|---:|---:|"]
    for name in CELLS:
        parts = [name.replace("_off", ", skills off").replace("_", " at ", 1).split("_")[0]
                 + (", skills off" if name.endswith("_off") else "")]
        for base, conditions in (("original_mujoco", ("corrected", "uncapped")), ("original_fast", ("swapped",))):
            start = column(f"{base}_{name}")
            parts.append(cell(start, False))
            for condition in conditions:
                now = column(f"{condition}_{name}")
                results[f"{condition}:{name}"] = {"success": now.mean(), "change": (now - start).mean(),
                                                  "ci95": interval(now - start), "flipped": flips[condition, name]}
                parts.append(f"{cell(now, False)}, {cell(now - start)}, {flips[condition, name]:.1%}")
        lines.append(f"| {' | '.join(parts)} |")
    lines += ["", "## Secondary gaps", "", "Unadjusted 95% intervals.", "",
              "| Steps | Gap | Original | Corrected | Uncapped |", "|---|---|---:|---:|---:|"]
    for title, function in [(name, lambda c, s, name=name: gap(c, name, s)) for name in GAPS] + [
            ("reuse − unused", lambda c, s: column(f"{c}_{label('reuse', *s)}") - column(f"{c}_{label('unused', *s)}"))]:
        for setting in SETTINGS:
            values = {c: function(c, setting) for c in ("original_mujoco", "corrected", "uncapped")}
            results[f"secondary:{title}@{setting[0]}x"] = {
                c: {"difference": v.mean(), "ci95": interval(v)} for c, v in values.items()}
            lines.append(f"| {setting[0]}× | {title} | {' | '.join(cell(v) for v in values.values())} |")
    lines += ["", "Uncapped inputs lie outside what the networks saw in training, so that column cannot show whether "
              "learners would benefit from an uncapped reading. Intervals resample whole training seeds 20,000 times. "
              f"The original condition was rerun for {len(CHECK_SEEDS)} seeds and matched every saved field.", "",
              "[Protocol](../../RETEST.md) · [Seed table](seeds.csv) · [Contrasts](contrasts.json) · "
              "[Manifest](manifest.json)", ""]
    (path / "contrasts.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (path / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def digest(source, seeds):
    files = [ROOT / "RETEST.md", ROOT / "embodied/retest.py", ROOT / "embodied/masked_transfer.py"]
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
                        "cells": CELLS, "conditions": list(CONDITIONS), "check_seeds": CHECK_SEEDS,
                        "torch": str(torch.__version__), "numpy": np.__version__, "mujoco": mujoco.__version__,
                        "sha256_before_run": before})
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if not args.development and not (args.path / "reproduced.json").exists():
            for job in [pool.submit(reproduces, seed, source, name) for seed in CHECK_SEEDS for name in ENGINES]:
                job.result()
            (args.path / "reproduced.json").write_text(json.dumps({"seeds": CHECK_SEEDS, "engines": list(ENGINES),
                                                                   "cells": list(CELLS)}), encoding="utf-8")
            print(f"Original records reproduced in {perf_counter() - start:.0f}s", flush=True)
        jobs = [pool.submit(run, seed, source, condition, args.path) for condition in CONDITIONS for seed in seeds
                if not (args.path / f"{seed}_{condition}.json").exists()]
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
