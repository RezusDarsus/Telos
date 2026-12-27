"""Update-level and step-budget tuning on seeds reserved for that purpose. See TUNING.md."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from .environment import assay_mobility
from .learning import DISCOUNT
from .lifetime import LIFETIME, evaluate, seeds_for
from .matched import BUDGET, BudgetLearner, Exhausted, meter
from .mechanism import FIELDS, ROOT, TEST_MAPS, interval, primitive_updates, reactive_arm, recorder

TUNING_SEEDS = tuple(range(500, 530))
DEVELOPMENT_SEEDS = (96,)
LEVELS = (1, 2, 4, 8)
SCALES = (1, 3)
ASSAY = 12


@dataclass(frozen=True)
class Arm:
    search: bool = True
    execute: bool = True


ARMS = {"primitive": Arm(search=False, execute=False), "reuse": Arm()}


class ScheduledLearner(BudgetLearner):
    """Updates fall due by simulator steps used, whatever the steps were spent on."""

    def __init__(self, seed, level):
        super().__init__(seed, capacity=40_000)
        self.level = level
        self.elapsed = lambda: 0

    def train(self):
        due = self.level * primitive_updates(self.elapsed())
        while len(self.buffer) >= 64 and self.updates < due:
            super().train()

    def store(self, log, primitives_only):
        """Add search steps to replay as primitive experience."""
        for before, action, reward, after, terminated in log:
            self.buffer.append((before, action, reward, after, 0.0 if terminated else DISCOUNT,
                                self.mask(after, primitives_only)))


def stage_run(agent, arm, seed, index, family, budget):
    counts, updates = {}, agent.updates
    with meter(counts, "assay", ASSAY):
        hint, _ = assay_mobility(family, seeds_for(seed, family, "assay", 1, index).start)
    agent.blocked.clear()
    agent.elapsed = lambda: index * (budget - ASSAY) + sum(counts.values()) - ASSAY

    def seeds(role, count):
        return seeds_for(seed, family, role, count, index)

    def search(name, limit, action, fallback):
        log = []
        with meter(counts, name, limit), recorder(log):
            try:
                result = action()
            except Exhausted:
                result = fallback()
        agent.store(log, primitives_only=not arm.execute)
        agent.train()
        return result

    def unscreened():
        agent.blocked.clear()
        return [{"reason": "transfer allowance exhausted"}]

    guard, proposal, training = [], None, []
    if arm.search:
        guard = search("guard", 420, lambda: agent.check_transfer(family, seeds("guard", 4), hint), unscreened)
    worlds = iter(seeds("train", budget))
    for finish in (budget // 2, budget):
        if finish == budget and arm.search:
            proposal = search("discovery", 780,
                              lambda: agent.discover(family, seeds("select", 2), seeds("validate", 2), hint),
                              lambda: {"accepted": False, "reason": "discovery allowance exhausted"})
        with meter(counts, f"train_to_{finish}", finish - sum(counts.values()), truncate=True):
            while sum(counts.values()) < finish:
                scenario = next(worlds)
                row = agent.episode(family, scenario, hint, learn=True, primitives_only=not arm.execute,
                                    epsilon=0.55 - 0.40 * sum(counts.values()) / budget)
                agent.train()
                training.append([scenario, row["steps"]])
    return {"family": family, "hint": hint, "counts": counts, "guard": guard, "proposal": proposal,
            "updates": agent.updates - updates, "maps_and_steps": training}


def label(name, scale, level):
    return f"{name}_{scale}x_{level}u"


def train_run(seed, name, scale, level, path):
    """Train and test one learner. The record is written last, so its presence means the run finished."""
    torch.set_num_threads(1)
    arm, budget, start = ARMS[name], BUDGET * scale, perf_counter()
    agent = ScheduledLearner(seed + 281, level)
    stages = [stage_run(agent, arm, seed, i, family, budget) for i, family in enumerate(LIFETIME)]
    elapsed, hint = perf_counter() - start, stages[0]["hint"]
    rows = evaluate(agent, "warehouse", seeds_for(seed, "warehouse", "test", TEST_MAPS), hint,
                    primitive_only=not arm.execute)
    identity = {"seed": seed, "arm": name, "scale": scale, "level": level}
    record = identity | {"training_seconds": elapsed, "updates": agent.updates, "stages": stages,
                         "tests": [{k: row[k] for k in FIELDS} for row in rows]}
    stem = f"{seed}_{label(name, scale, level)}"
    torch.save(identity | {"network": agent.net.state_dict(), "skills": [asdict(s) for s in agent.skills],
                           "blocked": sorted(agent.blocked), "warehouse_hint": hint}, path / f"{stem}.pt")
    partial = path / f"{stem}.partial"
    partial.write_text(json.dumps(record), encoding="utf-8")
    partial.replace(path / f"{stem}.json")
    return stem


def check(record, seed, name, scale, level):
    """Reconcile one run with the protocol before it reaches the analysis."""
    arm, budget, stages = ARMS[name], BUDGET * scale, record["stages"]
    where = f"{seed} {label(name, scale, level)}"
    if [record[k] for k in ("seed", "arm", "scale", "level")] != [seed, name, scale, level]:
        raise ValueError(f"Wrong identity for {where}")
    if [s["family"] for s in stages] != list(LIFETIME):
        raise ValueError(f"Wrong stages for {where}")
    if record["updates"] != level * primitive_updates(len(LIFETIME) * (budget - ASSAY)):
        raise ValueError(f"Updates off schedule for {where}")
    for i, stage in enumerate(stages):
        counts, worlds = stage["counts"], stage["maps_and_steps"]
        practice = sum(v for k, v in counts.items() if k.startswith("train_to_"))
        if (sum(counts.values()) != budget or practice != sum(w[1] for w in worlds) or
                ("discovery" in counts) != arm.search or
                [w[0] for w in worlds] != list(seeds_for(seed, stage["family"], "train", len(worlds), i))):
            raise ValueError(f"Budget or map mismatch for {where}, stage {i}")
    if [r["scenario_seed"] for r in record["tests"]] != list(seeds_for(seed, "warehouse", "test", TEST_MAPS)):
        raise ValueError(f"Wrong test maps for {where}")
    if not arm.execute and any(r["option_calls"] for r in record["tests"]):
        raise ValueError(f"Skill executed in {where}")


def choose(rates):
    """Pick one shared level per step budget by mean success over learners. Ties go to fewer updates."""
    return {scale: max(LEVELS, key=lambda level: (mean(rates[name, scale, level] for name in ARMS), -level))
            for scale in SCALES}


def report(path):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["development"] or manifest["seeds"] != list(TUNING_SEEDS):
        raise ValueError("The full tuning run is required")
    settings = [(name, scale, level) for scale in SCALES for level in LEVELS for name in ARMS]
    table = []
    for seed in TUNING_SEEDS:
        row = {"seed": seed}
        for setting in settings:
            record = json.loads((path / f"{seed}_{label(*setting)}.json").read_text(encoding="utf-8"))
            check(record, seed, *setting)
            row[label(*setting)] = mean(r["success"] for r in record["tests"])
        hand = json.loads((path / f"{seed}_reactive.json").read_text(encoding="utf-8"))["tests"]["deployed"]
        if [r["scenario_seed"] for r in hand] != list(seeds_for(seed, "warehouse", "test", TEST_MAPS)):
            raise ValueError(f"Wrong reactive test maps for {seed}")
        row["reactive"] = mean(r["success"] for r in hand)
        table.append(row)
    with (path / "seeds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    def column(key):
        return [100 * row[key] for row in table]

    rates = {setting: mean(column(label(*setting))) for setting in settings}
    chosen = choose(rates)
    lines = ["# Tuning update levels and step budgets", "",
             f"{len(table)} tuning seeds, {TEST_MAPS} warehouse return maps each. Simulation only. This run chooses "
             "settings; the final study tests them on fresh seeds. Intervals are unadjusted 95% seed bootstraps.", "",
             "| Steps | Updates | primitive | reuse | Mean of both | reuse − primitive | Chosen |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for scale in SCALES:
        for level in LEVELS:
            cells = []
            for name in ARMS:
                low, high = interval(column(label(name, scale, level)))
                cells.append(f"{rates[name, scale, level]:.1f}% ({low:.1f} to {high:.1f})")
            gap = [a - b for a, b in zip(column(label("reuse", scale, level)), column(label("primitive", scale, level)))]
            low, high = interval(gap)
            total = level * primitive_updates(len(LIFETIME) * (BUDGET * scale - ASSAY))
            lines.append(f"| {scale}× | {level}× ({total:,}) | {' | '.join(cells)} | "
                         f"{mean(rates[name, scale, level] for name in ARMS):.1f}% | "
                         f"{mean(gap):+.1f} ({low:+.1f} to {high:+.1f}) | {'Yes' if chosen[scale] == level else ''} |")
    low, high = interval(column("reactive"))
    lines += ["", f"The hand-written controller reached {mean(column('reactive')):.1f}% ({low:.1f} to {high:.1f}) "
              "on the same maps.", ""]
    own = {name: {scale: max(LEVELS, key=lambda level: (rates[name, scale, level], -level)) for scale in SCALES}
           for name in ARMS}
    for scale in SCALES:
        lines.append(f"- At {scale}× steps, the shared choice is {chosen[scale]}× updates. "
                     f"Alone, primitive did best at {own['primitive'][scale]}× and reuse at {own['reuse'][scale]}×.")
    lines += ["", "[Protocol](../../TUNING.md) · [Seed table](seeds.csv) · [Choice](choice.json) · "
              "[Manifest](manifest.json)", ""]
    (path / "choice.json").write_text(json.dumps({"shared": chosen, "own": own}, indent=2), encoding="utf-8")
    (path / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def digest():
    names = ["TUNING.md"] + [f"embodied/{m}.py" for m in ("tuning", "mechanism", "matched", "learning", "lifetime",
                                                          "environment", "worlds", "physics")]
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def prepare(path, manifest):
    """Start a run, or resume one only if nothing that defines it has changed."""
    saved, current = path / "manifest.json", json.loads(json.dumps(manifest))
    if path.exists():
        if not saved.exists() or json.loads(saved.read_text(encoding="utf-8")) != current:
            raise ValueError("This folder holds a different run")
        return
    path.mkdir(parents=True)
    saved.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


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
    seeds = DEVELOPMENT_SEEDS if args.development else TUNING_SEEDS
    manifest = {"seeds": seeds, "development": args.development, "arms": {k: asdict(v) for k, v in ARMS.items()},
                "levels": LEVELS, "scales": SCALES, "families": LIFETIME, "test_maps": TEST_MAPS,
                "torch": str(torch.__version__), "numpy": np.__version__, "sha256_before_run": digest()}
    prepare(args.path, manifest)
    # Longest runs go first so that workers finish together.
    runs = [(seed, name, scale, level) for scale in reversed(SCALES) for level in reversed(LEVELS)
            for seed in seeds for name in ARMS]
    waiting = [run for run in runs if not (args.path / f"{run[0]}_{label(*run[1:])}.json").exists()]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(train_run, *run, args.path) for run in waiting]
        jobs += [pool.submit(reactive_arm, seed, args.path) for seed in seeds]
        for done, job in enumerate(as_completed(jobs), 1):
            job.result()
            if done % 20 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} runs in {perf_counter() - start:.0f}s", flush=True)
    if digest() != manifest["sha256_before_run"]:
        raise RuntimeError("Protocol or code changed during the run")
    if not args.development:
        report(args.path)


if __name__ == "__main__":
    main()
