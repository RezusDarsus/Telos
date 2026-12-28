"""Three-arm test of discovered skills at tuned update levels, on fresh seeds. See FINAL.md."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from . import tuning
from .lifetime import LIFETIME, seeds_for
from .mechanism import ROOT, TEST_MAPS, interval, reactive_arm
from .tuning import DEVELOPMENT_SEEDS, Arm, label, prepare

MAIN_SEEDS = tuple(range(600, 1000))
SETTINGS = ((1, 2), (3, 1))  # Step scale and update level, from results/tuning/choice.json.
ARMS = {"primitive": Arm(search=False, execute=False), "reuse": Arm(), "unused": Arm(execute=False)}
PRIMARY = (("reuse", "primitive"), ("reuse", "unused"))
SMALL = 5.0


def train_run(*run):
    with patch.dict(tuning.ARMS, ARMS):
        return tuning.train_run(*run)


def check(*record):
    with patch.dict(tuning.ARMS, ARMS):
        tuning.check(*record)


def load(path, seeds):
    table = []
    for seed in seeds:
        hand = json.loads((path / f"{seed}_reactive.json").read_text(encoding="utf-8"))["tests"]["deployed"]
        if [r["scenario_seed"] for r in hand] != list(seeds_for(seed, "warehouse", "test", TEST_MAPS)):
            raise ValueError(f"Wrong reactive test maps for {seed}")
        row = {"seed": seed, "reactive_success": mean(r["success"] for r in hand),
               "reactive_contacts": mean(r["contacts"] for r in hand)}
        for scale, level in SETTINGS:
            for name in ARMS:
                key = label(name, scale, level)
                record = json.loads((path / f"{seed}_{key}.json").read_text(encoding="utf-8"))
                check(record, seed, name, scale, level)
                for field in ("success", "contacts", "option_calls"):
                    row[f"{key}_{field}"] = mean(r[field] for r in record["tests"])
                row[f"{key}_updates"] = record["updates"]
                row[f"{key}_admitted"] = sum(bool(s["proposal"] and s["proposal"]["accepted"])
                                             for s in record["stages"])
        table.append(row)
    return table


def verdict(low, high):
    words = (["Resolved"] if low > 0 or high < 0 else []) + (["Small"] if -SMALL < low and high < SMALL else [])
    return " and ".join(words).capitalize() or "Unresolved"


def report(path):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["development"] or manifest["seeds"] != list(MAIN_SEEDS):
        raise ValueError("The full main run is required")
    table = load(path, MAIN_SEEDS)
    with (path / "seeds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    def average(key):
        return mean(row[key] for row in table)

    def difference(left, right):
        return [100 * (row[f"{left}_success"] - row[f"{right}_success"]) for row in table]

    total = len(table) * TEST_MAPS
    lines = ["# Do discovered skills help once training is fair?", "",
             f"{len(table)} fresh training seeds and {TEST_MAPS} warehouse return maps per seed, at the update levels "
             "chosen in tuning. Arms at the same budget make the same number of updates. Simulation only.", "",
             "| Steps | Controller | Goals / attempts | Success | Contacts | Skill calls | Updates | Skills admitted per learner |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for scale, level in SETTINGS:
        for name in ARMS:
            key = label(name, scale, level)
            rate = average(f"{key}_success")
            lines.append(f"| {scale}× | {name} | {round(rate * total):,}/{total:,} | {rate:.1%} | "
                         f"{average(key + '_contacts'):.2f} | {average(key + '_option_calls'):.2f} | "
                         f"{average(key + '_updates'):,.0f} | {average(key + '_admitted'):.2f} |")
    rate = average("reactive_success")
    lines.append(f"| — | reactive | {round(rate * total):,}/{total:,} | {rate:.1%} | "
                 f"{average('reactive_contacts'):.2f} | — | — | — |")
    results, count = {}, len(PRIMARY) * len(SETTINGS)
    lines += ["", "## Primary contrasts", "",
              f"| Steps | Contrast | Difference (pp) | 95% interval | Adjusted {100 - 5 / count:.2f}% interval | Reading |",
              "|---|---|---:|---:|---:|---|"]
    for left, right in PRIMARY:
        for scale, level in SETTINGS:
            values = difference(label(left, scale, level), label(right, scale, level))
            narrow, wide = interval(values), interval(values, 1 - 0.05 / count)
            reading = verdict(*wide)
            results[f"{left}-{right}@{scale}x"] = {"difference": mean(values), "ci95": narrow, "adjusted": wide,
                                                   "reading": reading}
            lines.append(f"| {scale}× | {left} − {right} | {mean(values):+.1f} | {narrow[0]:+.1f} to {narrow[1]:+.1f} | "
                         f"{wide[0]:+.1f} to {wide[1]:+.1f} | {reading} |")
    lines += ["", "## Secondary contrasts", "", "Unadjusted intervals.", "",
              "| Steps | Contrast | Difference (pp) | 95% interval |", "|---|---|---:|---:|"]
    for scale, level in SETTINGS:
        for left, right in (("unused", "primitive"), ("reactive", "primitive"), ("reactive", "reuse")):
            values = difference(left if left == "reactive" else label(left, scale, level), label(right, scale, level))
            low, high = interval(values)
            results[f"{left}-{right}@{scale}x"] = {"difference": mean(values), "ci95": (low, high)}
            lines.append(f"| {scale}× | {left} − {right} | {mean(values):+.1f} | {low:+.1f} to {high:+.1f} |")
    lines += ["", f"Intervals resample whole training seeds 20,000 times. Resolved means the adjusted interval excludes "
              f"zero. Small means it lies within ±{SMALL:.0f} points. Unresolved is not evidence of no effect.", "",
              "[Protocol](../../FINAL.md) · [Seed table](seeds.csv) · [Contrasts](contrasts.json) · "
              "[Manifest](manifest.json)", ""]
    (path / "contrasts.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (path / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def digest():
    names = ["FINAL.md", "TUNING.md"] + [f"embodied/{m}.py" for m in (
        "final", "tuning", "mechanism", "matched", "learning", "lifetime", "environment", "worlds", "physics")]
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        report(args.path)
        return
    seeds = DEVELOPMENT_SEEDS if args.development else MAIN_SEEDS
    manifest = {"seeds": seeds, "development": args.development, "arms": {k: asdict(v) for k, v in ARMS.items()},
                "settings": SETTINGS, "families": LIFETIME, "test_maps": TEST_MAPS,
                "torch": str(torch.__version__), "numpy": np.__version__, "sha256_before_run": digest()}
    prepare(args.path, manifest)
    # Longest runs go first so that workers finish together.
    runs = [(seed, name, *setting) for setting in reversed(SETTINGS) for seed in seeds for name in ARMS]
    waiting = [run for run in runs if not (args.path / f"{run[0]}_{label(*run[1:])}.json").exists()]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(train_run, *run, args.path) for run in waiting]
        jobs += [pool.submit(reactive_arm, seed, args.path) for seed in seeds]
        for done, job in enumerate(as_completed(jobs), 1):
            job.result()
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} runs in {perf_counter() - start:.0f}s", flush=True)
    if digest() != manifest["sha256_before_run"]:
        raise RuntimeError("Protocol or code changed during the run")
    if not args.development:
        report(args.path)


if __name__ == "__main__":
    main()
