"""Paired warehouse deployment test. The analysis helpers use the standard library."""

import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter


SEEDS = tuple(range(20, 25))
ARMS = ("enabled", "masked", "primitive")
METRICS = ("success", "contacts", "option_calls", "steps", "goal_distance")


def checkpoint_provenance(source):
    controllers = {}
    for regime in ("lifelong", "primitive"):
        for seed in SEEDS:
            label = f"{regime}_s{seed}"
            path = f"{label}/final.pt"
            controllers[label] = {"regime": regime, "training_seed": seed, "checkpoint": path,
                                  "sha256": sha256((source / path).read_bytes()).hexdigest()}
    return controllers


def maps(seed):
    start = 120_000_000 + seed * 1_000
    return range(start, start + 100)


def paired_interval(values):
    """Enumerate the finite bootstrap distribution, preserving paired training seeds."""
    if len(values) != len(SEEDS):
        raise ValueError("Expected five independent training pairs")
    draws = sorted(mean(sample) for sample in product(values, repeat=len(values)))
    return tuple(draws[ceil(len(draws) * q) - 1] for q in (.025, .975))


def summarize(seed, rows):
    by_arm = {arm: {} for arm in ARMS}
    for row in rows:
        arm = by_arm[row["arm"]]
        scenario = row["scenario_seed"]
        if row["training_seed"] != seed or scenario in arm:
            raise ValueError("Unexpected training seed or duplicate map")
        if row["arm"] != "enabled" and row["option_calls"]:
            raise ValueError("Option used while disabled")
        arm[scenario] = row
    summary = {"training_seed": seed}
    for name, arm in by_arm.items():
        if arm.keys() != set(maps(seed)):
            raise ValueError("Missing or mismatched maps")
        for metric in METRICS:
            summary[f"{name}_{metric}"] = mean(row[metric] for row in arm.values())
    for name in ARMS[1:]:
        delta = [by_arm["enabled"][i]["success"] - by_arm[name][i]["success"] for i in maps(seed)]
        summary[f"enabled_minus_{name}_pp"] = 100 * sum(delta) / len(delta)
        summary[f"wins_vs_{name}"] = delta.count(1)
        summary[f"losses_vs_{name}"] = delta.count(-1)
    return summary


def evaluate_pair(source, seed):
    from .learning import Learner
    from .worlds import LIFETIME

    models = {}
    for regime in ("lifelong", "primitive"):
        directory = source / f"{regime}_s{seed}"
        metadata = json.loads((directory / "summary.json").read_text())
        if (metadata["seed"], metadata["regime"]) != (seed, regime):
            raise ValueError(f"Incorrect checkpoint metadata in {directory}")
        learner = Learner.load(directory / "final.pt")
        learner.net.eval()
        hint = metadata["hint_memory"]["warehouse"]
        original = json.loads((directory / "evaluation.json").read_text())
        reference = original[str(len(LIFETIME) - 1)]["warehouse"]
        if len(reference) != 10:
            raise ValueError("Expected ten recorded warehouse episodes")
        for record in reference:
            replay = learner.episode("warehouse", record["scenario_seed"], hint)
            if any(replay[k] != record[k] for k in ("success", "contacts", "steps", "option_calls")):
                raise RuntimeError(f"Reference replay mismatch for {directory}, {record['scenario_seed']}")
        models[regime] = (learner, hint)

    rows = []
    for scenario in maps(seed):
        for arm in ARMS:
            learner, hint = models["primitive" if arm == "primitive" else "lifelong"]
            result = learner.episode("warehouse", scenario, hint, learn=False, epsilon=0.0,
                                     primitives_only=arm == "masked")
            rows.append({"training_seed": seed, "scenario_seed": scenario, "arm": arm,
                         **{k: result[k] for k in METRICS}, "success": int(result["success"])})
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(pairs):
    lines = [
        "# Frozen warehouse return", "",
        "Each training pair faced 100 new maps shared across all three controllers. "
        "The five training pairs are the independent units. All 100 original reference episodes "
        "matched saved success, contacts, steps and option-call counts before analysis.", "",
        "| Training seed | Enabled | Masked | Primitive | Enabled minus masked (pp) | Enabled minus primitive (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in pairs:
        lines.append(f"| {row['training_seed']} | {row['enabled_success']:.0%} | {row['masked_success']:.0%} | "
                     f"{row['primitive_success']:.0%} | {row['enabled_minus_masked_pp']:+.1f} | "
                     f"{row['enabled_minus_primitive_pp']:+.1f} |")
    lines += ["", "## Paired success differences", ""]
    for name in ARMS[1:]:
        values = [row[f"enabled_minus_{name}_pp"] for row in pairs]
        low, high = paired_interval(values)
        wins = sum(row[f"wins_vs_{name}"] for row in pairs)
        losses = sum(row[f"losses_vs_{name}"] for row in pairs)
        lines += [f"**Enabled minus {name}** averaged {mean(values):+.1f} percentage points "
                  f"(descriptive 95% paired bootstrap interval {low:+.1f} to {high:+.1f}). "
                  f"On {wins} maps only the enabled controller succeeded. On {losses} only the comparator succeeded.", ""]
    lines += ["| Controller | Success | Contacts per episode | Option calls per episode |",
              "|---|---:|---:|---:|"]
    for name in ARMS:
        success, contacts, calls = (mean(row[f"{name}_{k}"] for row in pairs) for k in METRICS[:3])
        lines.append(f"| {name.title()} | {success:.1%} | {contacts:.2f} | {calls:.2f} |")
    lines += ["", "Enabled and masked share the same frozen lifelong weights. Primitive uses a separate "
              "continual learner trained without options. The primary mask contrast measures reliance at "
              "deployment. Training effects remain confounded by different interaction budgets in the original runs.",
              "", "Intervals enumerate all 3,125 ordered bootstrap samples of five seed pairs. With only five "
              "pairs the estimates remain uncertain. Additional maps cannot replace independent training seeds.",
              "", "[Protocol](../../FOLLOWUP.md) · [Episodes](episodes.csv) · [Seed pairs](seeds.csv) · [Manifest](manifest.json)", ""]
    return "\n".join(lines)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("results/embodied-replication"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    controllers = checkpoint_provenance(args.source)
    rows, pairs = [], []
    for seed in SEEDS:
        episodes = evaluate_pair(args.source, seed)
        rows.extend(episodes)
        pairs.append(summarize(seed, episodes))
        print(f"Verified training pair {seed}", flush=True)
    if checkpoint_provenance(args.source) != controllers:
        raise RuntimeError("Checkpoint changed during evaluation")
    write_csv(args.output / "episodes.csv", rows)
    write_csv(args.output / "seeds.csv", pairs)
    (args.output / "REPORT.md").write_text(report(pairs), encoding="utf-8")
    manifest = {"training_seeds": SEEDS, "arms": ARMS, "source": args.source.as_posix(),
                "controllers": controllers, "checksum_timing": "before and after evaluation",
                "family": "warehouse", "engine": "fast", "maps_per_pair": len(maps(SEEDS[0])),
                "episodes": len(rows), "reference_checks": 100, "torch": torch.__version__,
                "elapsed_seconds": perf_counter() - start, "status": "complete"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
