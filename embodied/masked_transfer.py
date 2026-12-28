"""Exploratory follow-up to CROSSCHECK.md, added after its results were read.

Does running skills hurt in MuJoCo, or are the networks trained with them worse there? Every final-study
`reuse` policy is retested with its skills switched off, on the maps and in the engines of the cross-check.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import torch

from . import learning
from .crosscheck import ENGINES, digest, maps_for, restore
from .final import MAIN_SEEDS, SETTINGS
from .lifetime import evaluate
from .mechanism import FIELDS, ROOT, interval
from .tuning import label, prepare

KEYS = tuple(label("reuse", *setting) for setting in SETTINGS)
SOURCE, PAIRED = ROOT / "results/final", ROOT / "results/crosscheck"


def seed_run(seed, path):
    torch.set_num_threads(1)
    tests = {}
    for name, engine in ENGINES.items():
        for key in KEYS:
            agent, hint = restore(SOURCE, seed, key)
            with patch.object(learning, "NavigationEnv", engine):
                rows = evaluate(agent, "warehouse", maps_for(seed), hint, primitive_only=True)
            tests[f"{name}_{key}"] = [{k: row[k] for k in FIELDS} for row in rows]
    partial = path / f"{seed}.partial"
    partial.write_text(json.dumps({"seed": seed, "tests": tests}), encoding="utf-8")
    partial.replace(path / f"{seed}.json")


def report(path):
    table = []
    for seed in MAIN_SEEDS:
        masked = json.loads((path / f"{seed}.json").read_text(encoding="utf-8"))["tests"]
        paired = json.loads((PAIRED / f"{seed}.json").read_text(encoding="utf-8"))["tests"]
        row = {"seed": seed}
        for engine in ENGINES:
            for key in KEYS:
                off, on = masked[f"{engine}_{key}"], paired[engine][key]
                if [r["scenario_seed"] for r in off] != [r["scenario_seed"] for r in on] or any(
                        r["option_calls"] for r in off):
                    raise ValueError(f"Mismatched evaluation for {seed} {engine} {key}")
                row[f"{engine}_{key}_enabled"] = mean(r["success"] for r in on)
                row[f"{engine}_{key}_masked"] = mean(r["success"] for r in off)
                row[f"{engine}_{key}_primitive"] = mean(
                    r["success"] for r in paired[engine][key.replace("reuse", "primitive")])
        table.append(row)
    with (path / "seeds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    lines = ["# Is it the skills or the network? · exploratory follow-up", "",
             "Added after the [cross-check](../crosscheck/REPORT.md) was read, so these contrasts were not planned. The "
             f"same {len(table)} `reuse` policies per budget run with skills on or off, on the same maps. Differences "
             "are in percentage points with unadjusted 95% seed bootstraps. Simulation only.", "",
             "| Steps | Engine | Skills on | Skills off | On − off, same weights | Skills off − primitive learner |",
             "|---|---|---:|---:|---:|---:|"]
    results = {}
    for (scale, _), key in zip(SETTINGS, KEYS):
        for engine in ENGINES:
            on, off, plain = ([100 * row[f"{engine}_{key}_{mode}"] for row in table]
                              for mode in ("enabled", "masked", "primitive"))
            cells = []
            for name, left, right in (("on-off", on, off), ("off-primitive", off, plain)):
                gap = [a - b for a, b in zip(left, right)]
                low, high = interval(gap)
                results[f"{engine}@{scale}x:{name}"] = {"difference": mean(gap), "ci95": (low, high)}
                cells.append(f"{mean(gap):+.1f} ({low:+.1f} to {high:+.1f})")
            results[f"{engine}@{scale}x:success"] = {"on": mean(on), "off": mean(off)}
            lines.append(f"| {scale}× | {'MuJoCo' if engine == 'mujoco' else 'Training simulator'} | {mean(on):.1f}% | "
                         f"{mean(off):.1f}% | {' | '.join(cells)} |")
    lines += ["", "[Seed table](seeds.csv) · [Contrasts](contrasts.json) · [Manifest](manifest.json)", ""]
    (path / "contrasts.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (path / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        report(args.path)
        return
    prepare(args.path, {"seeds": MAIN_SEEDS, "policies": KEYS, "planned": False,
                        "sha256_before_run": digest(SOURCE, MAIN_SEEDS)})
    waiting = [seed for seed in MAIN_SEEDS if not (args.path / f"{seed}.json").exists()]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(seed_run, seed, args.path) for seed in waiting]
        for done, job in enumerate(as_completed(jobs), 1):
            job.result()
            if done % 50 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} seeds in {perf_counter() - start:.0f}s", flush=True)
    report(args.path)


if __name__ == "__main__":
    main()
