"""Fresh-seed, interaction-matched continual navigation study. See MATCHED.md."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from .environment import NavigationEnv, assay_mobility
from .learning import Learner
from .lifetime import LIFETIME, SPLITS, evaluate, seeds_for

BUDGET = 1800
TEST_MAPS = 10
MAIN_SEEDS = tuple(range(100, 146))


class BudgetLearner(Learner):
    """Bound search costs, keeping the inherited score and admission criteria."""

    def score_candidate(self, skill, starts, minimum):
        eligible = ((env, obs) for env, obs in starts if skill.eligible(obs))
        return super().score_candidate(skill, islice(eligible, 4), minimum)


class Exhausted(Exception):
    """A search must discard its result if its allowance runs out."""


@contextmanager
def meter(counts, name, limit, *, truncate=False):
    """Count all instances, including deep copies, in one isolated worker."""
    original = NavigationEnv.step
    counts[name] = 0

    def measured(env, action):
        if counts[name] >= limit:
            raise Exhausted
        if truncate:
            env.horizon = min(env.horizon, env.ticks + limit - counts[name])
        result = original(env, action)
        counts[name] += 1
        return result

    with patch.object(NavigationEnv, "step", measured):
        yield


def stage_run(agent, seed, index, family, options):
    counts = {}
    updates = agent.updates
    with meter(counts, "assay", 12):
        hint, _ = assay_mobility(family, seeds_for(seed, family, "assay", 1, index).start)
    agent.blocked.clear()
    guard, proposal = [], None
    if options:
        with meter(counts, "guard", 420):
            try:
                guard = agent.check_transfer(family, seeds_for(seed, family, "guard", 4, index), hint)
            except Exhausted:
                agent.blocked.clear()
                guard = [{"reason": "transfer allowance exhausted"}]
    worlds = iter(seeds_for(seed, family, "train", BUDGET, index))
    training = []
    for finish in (BUDGET // 2, BUDGET):
        if finish == BUDGET and options:
            with meter(counts, "discovery", 780):
                try:
                    proposal = agent.discover(family, seeds_for(seed, family, "select", 2, index),
                                              seeds_for(seed, family, "validate", 2, index), hint)
                except Exhausted:
                    proposal = {"accepted": False, "reason": "discovery allowance exhausted"}
        remaining = finish - sum(counts.values())
        with meter(counts, f"train_to_{finish}", remaining, truncate=True):
            while sum(counts.values()) < finish:
                scenario = next(worlds)
                row = agent.episode(family, scenario, hint, learn=True, primitives_only=not options,
                                    epsilon=0.55 - 0.40 * sum(counts.values()) / BUDGET)
                training.append([scenario, row["steps"]])
    if sum(counts.values()) != BUDGET or sum(r[1] for r in training) != sum(
            v for k, v in counts.items() if k.startswith("train_to_")):
        raise RuntimeError("Training interaction count mismatch")
    return {"family": family, "hint": hint, "counts": counts, "guard": guard, "proposal": proposal,
            "updates": agent.updates - updates, "maps_and_steps": training}


def train_arm(path, seed, options):
    start = perf_counter()
    agent = BudgetLearner(seed + 281)
    stages = [stage_run(agent, seed, i, family, options) for i, family in enumerate(LIFETIME)]
    elapsed = perf_counter() - start
    hint = stages[0]["hint"]
    label = "lifelong" if options else "primitive"
    name = f"{seed}_{label}.pt"
    torch.save({"seed": seed, "regime": label, "network": agent.net.state_dict(),
                "skills": [asdict(s) for s in agent.skills], "blocked": sorted(agent.blocked),
                "warehouse_hint": hint}, path / name)
    tests = seeds_for(seed, "warehouse", "test", TEST_MAPS)
    outcomes = {}
    for mode in ([label, "masked"] if options else [label]):
        rows = evaluate(agent, "warehouse", tests, hint, primitive_only=mode != "lifelong")
        outcomes[mode] = [{k: row[k] for k in ("scenario_seed", "success", "contacts", "option_calls", "steps")}
                          for row in rows]
    return {"checkpoint": name, "training_seconds": elapsed, "stages": stages, "updates": agent.updates,
            "steps": sum(sum(stage["counts"].values()) for stage in stages), "tests": outcomes}


def pair(path, seed):
    torch.set_num_threads(1)
    arms = [train_arm(path, seed, options) for options in (True, False)]
    (path / f"{seed}.json").write_text(json.dumps(arms, indent=2), encoding="utf-8")
    return summarize(seed, arms)


def summarize(seed, arms):
    """Reconcile actual simulator calls and test maps before aggregating."""
    if len(arms) != 2:
        raise ValueError(f"Incomplete pair {seed}")
    record = {"seed": seed}
    for arm, mode in zip(arms, ("lifelong", "primitive")):
        expected = {"lifelong", "masked"} if mode == "lifelong" else {"primitive"}
        if set(arm["tests"]) != expected or arm["checkpoint"] != f"{seed}_{mode}.pt":
            raise ValueError(f"Wrong policy for seed {seed}")
        stages = arm["stages"]
        if tuple(s["family"] for s in stages) != tuple(LIFETIME) or (
                sum(s["updates"] for s in stages) != arm["updates"] or arm["steps"] != BUDGET * len(stages)):
            raise ValueError(f"Inconsistent training totals for seed {seed}")
        for i, stage in enumerate(stages):
            counts = stage["counts"]
            worlds = stage["maps_and_steps"]
            maps = list(seeds_for(seed, stage["family"], "train", len(worlds), i))
            if (sum(counts.values()) != BUDGET or counts["assay"] != 12 or
                    [w[0] for w in worlds] != maps or
                    sum(w[1] for w in worlds) != counts["train_to_900"] + counts["train_to_1800"]):
                raise ValueError(f"Training budget mismatch for seed {seed}, stage {i}")
        for key in ("steps", "updates", "training_seconds"):
            record[mode + "_" + key] = arm[key]
        for label, rows in arm["tests"].items():
            if [r["scenario_seed"] for r in rows] != list(seeds_for(seed, "warehouse", "test", TEST_MAPS)):
                raise ValueError(f"Unmatched evaluation maps for seed {seed}")
            if label != "lifelong" and any(r["option_calls"] for r in rows):
                raise ValueError(f"Illegal option use by {label} for seed {seed}")
            for key in ("success", "contacts", "option_calls"):
                record[label + "_" + key] = mean(row[key] for row in rows)
            record[label + "_test_steps"] = sum(row["steps"] for row in rows)
    record["difference_pp"] = 100 * (record["lifelong_success"] - record["primitive_success"])
    return record


def write_summary(path, rows):
    with (path / "seeds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["seed"]))


def interval(deltas):
    if len(deltas) != len(MAIN_SEEDS):
        raise ValueError("Expected all 46 pairs")
    draws = np.random.default_rng(7294).choice(deltas, (20_000, len(deltas)))
    return np.quantile(draws.mean(axis=1), [0.025, 0.975])


def report(path):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["development"] or manifest["seeds"] != list(MAIN_SEEDS):
        raise ValueError("A full main run is required")
    rows, screens = [], []
    for seed in MAIN_SEEDS:
        arms = json.loads((path / f"{seed}.json").read_text(encoding="utf-8"))
        rows.append(summarize(seed, arms))
        if manifest["test_seed_lists"][str(seed)] != list(seeds_for(seed, "warehouse", "test", TEST_MAPS)):
            raise ValueError(f"Manifest map mismatch for {seed}")
        for mode, arm in zip(("lifelong", "primitive"), arms):
            saved = torch.load(path / arm["checkpoint"], map_location="cpu", weights_only=True)
            if (saved["seed"] != seed or saved["regime"] != mode or
                    saved["warehouse_hint"] != arm["stages"][0]["hint"] or
                    len(saved["skills"]) != sum(bool(s["proposal"] and s["proposal"]["accepted"])
                                               for s in arm["stages"])):
                raise ValueError(f"Checkpoint mismatch for {seed}")
        screens.extend(arms[0]["stages"])
    with (path / "seeds.csv").open(encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    if len(table) != len(rows) or any(float(t[k]) != r[k] for t, r in zip(table, rows) for k in r):
        raise ValueError("Per-seed table disagrees with pair records")

    def avg(key):
        return mean(r[key] for r in rows)

    primary = [r["difference_pp"] for r in rows]
    diagnostic = [100 * (r["lifelong_success"] - r["masked_success"]) for r in rows]
    lo, hi = interval(primary)
    low, high = interval(diagnostic)
    calls = sum(r["lifelong_option_calls"] > 0 for r in rows)
    accepted = sum(s["proposal"]["accepted"] for s in screens)
    exhausted = sum("exhausted" in str(s["proposal"]) or "exhausted" in str(s["guard"]) for s in screens)
    lines = ["# Warehouse return under equal interaction budgets", "",
             f"Across {len(rows)} fresh training pairs, option discovery minus primitive-only training "
             f"was **{mean(primary):+.1f} percentage points** in warehouse success "
             f"(95% paired bootstrap interval {lo:+.1f} to {hi:+.1f}).", "",
             "| Policy | Goals / attempts | Success | Contacts per attempt | Option calls per attempt |",
             "|---|---:|---:|---:|---:|"]
    for key, name in (("lifelong", "Option discovery"), ("masked", "Same weights, options disabled"),
                      ("primitive", "Primitive-only training")):
        rate = avg(key + "_success")
        total = len(rows) * TEST_MAPS
        lines.append(f"| {name} | {round(rate * total)}/{total} | {rate:.1%} | "
                     f"{avg(key + '_contacts'):.2f} | {avg(key + '_option_calls'):.2f} |")
    lines += ["", f"With the same trained weights, enabling options changed success by "
              f"{mean(diagnostic):+.1f} points ({low:+.1f} to {high:+.1f}). This secondary comparison "
              "isolates access at deployment. The primary comparison includes the cost of learning those options.",
              "", "## Budget audit", "",
              f"Each policy received {len(LIFETIME) * BUDGET:,} training interactions. The discovery arm spent "
              f"{sum(s['counts']['guard'] + s['counts']['discovery'] for s in screens)/len(rows):,.1f} "
              "on average on transfer checks and discovery, including candidate and baseline branches. "
              f"It admitted {accepted} programs across {len(screens)} rounds. {calls} of {len(rows)} learners "
              f"used options in warehouse testing. {exhausted} stages exhausted a search allowance.",
              "", f"Mean optimizer updates were {avg('lifelong_updates'):,.1f} with discovery and "
              f"{avg('primitive_updates'):,.1f} with primitive training. Mean training times were "
              f"{avg('lifelong_training_seconds'):.2f} and {avg('primitive_training_seconds'):.2f} seconds "
              "respectively, including initialization under concurrent CPU load. Map counts and gradient updates "
              "can differ. These results concern the specified budget and cannot identify the cause of a "
              "difference in training outcomes.", "",
              "Ten frozen test maps were paired within each seed. Intervals resample 46 seed pairs "
              "20,000 times with replacement. The analysis reconciles the seed table against every stage log, "
              "test seed and checkpoint identity. Development seeds 98 and 99 are excluded.", "",
              "[Protocol](../../MATCHED.md) · [Manifest](manifest.json) · [Seed table](seeds.csv) · "
              "[Example pair with rejected warehouse proposal](100.json)", ""]
    (path / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    seeds = [99] if args.development else MAIN_SEEDS
    path = args.path
    if args.report_only:
        report(path)
        return
    path.mkdir(parents=True, exist_ok=False)
    manifest = {"seeds": seeds, "development": args.development, "steps_per_stage": BUDGET,
                "families": LIFETIME, "test_maps": TEST_MAPS, "workers": args.workers,
                "torch": str(torch.__version__), "numpy": np.__version__, "splits": SPLITS,
                "guard_cap": 420, "discovery_cap": 780, "eligible_sample_cap": 4,
                "selection_maps": 2, "validation_maps": 2, "guard_maps": 4,
                "test_seed_lists": {str(seed): list(seeds_for(seed, "warehouse", "test", TEST_MAPS))
                                    for seed in seeds}}
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(pair, path, seed) for seed in seeds]
        for result in as_completed(futures):
            rows.append(result.result())
            write_summary(path, rows)
            print(f"{len(rows)}/{len(seeds)} pairs in {perf_counter()-start:.1f}s", flush=True)
    if not args.development:
        report(path)


if __name__ == "__main__":
    main()
