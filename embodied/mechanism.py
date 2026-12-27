"""Five-arm study of why option discovery loses under a fixed budget. See MECHANISM.md."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from .environment import NavigationEnv, assay_mobility
from .learning import DISCOUNT
from .lifetime import LIFETIME, evaluate, seeds_for
from .matched import BUDGET, BudgetLearner, Exhausted, meter

TEST_MAPS = 50
MAIN_SEEDS = tuple(range(200, 280))
DEVELOPMENT_SEEDS = (97,)
FIELDS = ("scenario_seed", "success", "contacts", "option_calls", "steps")
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Arm:
    search: bool = True
    execute: bool = True
    reuse: bool = False
    match_updates: bool = False


ARMS = {
    "primitive": Arm(search=False, execute=False),
    "discovery": Arm(),
    "reuse": Arm(reuse=True),
    "updates": Arm(match_updates=True),
    "shadow": Arm(execute=False),
}
PRIMARY = (("shadow", "primitive", "Cost of search"),
           ("reuse", "discovery", "Value of reusing search experience"),
           ("updates", "discovery", "Value of matched updates"))
SECONDARY = (("discovery", "primitive", "Replication of the matched study"),
             ("discovery", "shadow", "Value of being able to execute skills"),
             ("reuse", "primitive", "Reuse against primitive learning"),
             ("updates", "primitive", "Matched updates against primitive learning"))


@contextmanager
def recorder(log):
    """Log each simulated transition, including those in copied environments."""
    reset, step = NavigationEnv.reset, NavigationEnv.step

    def tracked_reset(env, **kwargs):
        obs, info = reset(env, **kwargs)
        env.latest = obs
        return obs, info

    def tracked_step(env, action):
        before = env.latest
        result = step(env, action)
        env.latest = result[0]
        log.append((before, action, result[1], result[0], result[2]))
        return result

    with patch.object(NavigationEnv, "reset", tracked_reset), patch.object(NavigationEnv, "step", tracked_step):
        yield


def absorb(agent, log):
    """Store search steps as primitive experience, earning updates at the usual rate."""
    for before, action, reward, after, terminated in log:
        agent.buffer.append((before, action, reward, after, 0.0 if terminated else DISCOUNT, agent.mask(after)))
        agent.decisions += 1
        if agent.decisions % 5 == 0:
            agent.train()


def primitive_updates(steps):
    """Updates a primitive learner has made after this many navigation steps."""
    return max(0, steps // 5 - 12)  # Twelve opportunities pass before the buffer holds 64 transitions.


def search(agent, arm, counts, name, limit, action, fallback):
    log = []
    with meter(counts, name, limit), recorder(log):
        try:
            result = action()
        except Exhausted:
            result = fallback()
    if arm.reuse:
        absorb(agent, log)
    return result


def stage_run(agent, arm, seed, index, family):
    counts, updates = {}, agent.updates
    with meter(counts, "assay", 12):
        hint, _ = assay_mobility(family, seeds_for(seed, family, "assay", 1, index).start)
    agent.blocked.clear()

    def seeds(role, count):
        return seeds_for(seed, family, role, count, index)

    def unscreened():
        agent.blocked.clear()
        return [{"reason": "transfer allowance exhausted"}]

    guard, proposal, training = [], None, []
    if arm.search:
        guard = search(agent, arm, counts, "guard", 420,
                       lambda: agent.check_transfer(family, seeds("guard", 4), hint), unscreened)
    worlds = iter(seeds("train", BUDGET))
    for finish in (BUDGET // 2, BUDGET):
        if finish == BUDGET and arm.search:
            proposal = search(agent, arm, counts, "discovery", 780,
                              lambda: agent.discover(family, seeds("select", 2), seeds("validate", 2), hint),
                              lambda: {"accepted": False, "reason": "discovery allowance exhausted"})
        with meter(counts, f"train_to_{finish}", finish - sum(counts.values()), truncate=True):
            while sum(counts.values()) < finish:
                scenario = next(worlds)
                row = agent.episode(family, scenario, hint, learn=True, primitives_only=not arm.execute,
                                    epsilon=0.55 - 0.40 * sum(counts.values()) / BUDGET)
                training.append([scenario, row["steps"]])
                if arm.match_updates:
                    elapsed = index * (BUDGET - 12) + sum(counts.values()) - 12
                    while agent.updates < primitive_updates(elapsed):
                        agent.train()
    if sum(counts.values()) != BUDGET or sum(r[1] for r in training) != sum(
            v for k, v in counts.items() if k.startswith("train_to_")):
        raise RuntimeError("Training interaction count mismatch")
    return {"family": family, "hint": hint, "counts": counts, "guard": guard, "proposal": proposal,
            "updates": agent.updates - updates, "maps_and_steps": training}


def train_arm(seed, name, path=None, test_maps=TEST_MAPS):
    torch.set_num_threads(1)
    arm, start = ARMS[name], perf_counter()
    agent = BudgetLearner(seed + 281)
    stages = [stage_run(agent, arm, seed, i, family) for i, family in enumerate(LIFETIME)]
    elapsed, hint = perf_counter() - start, stages[0]["hint"]
    tests = {}
    for mode in ("deployed", "masked") if arm.execute else ("deployed",):
        rows = evaluate(agent, "warehouse", seeds_for(seed, "warehouse", "test", test_maps), hint,
                        primitive_only=mode == "masked" or not arm.execute)
        tests[mode] = [{k: row[k] for k in FIELDS} for row in rows]
    record = {"seed": seed, "arm": name, "training_seconds": elapsed, "updates": agent.updates,
              "steps": sum(sum(s["counts"].values()) for s in stages), "stages": stages, "tests": tests}
    if path:
        torch.save({"seed": seed, "arm": name, "network": agent.net.state_dict(),
                    "skills": [asdict(s) for s in agent.skills], "blocked": sorted(agent.blocked),
                    "warehouse_hint": hint}, path / f"{seed}_{name}.pt")
        (path / f"{seed}_{name}.json").write_text(json.dumps(record), encoding="utf-8")
    return seed, name


def reactive_arm(seed, path):
    from .physics import rollout

    rows = []
    for scenario in seeds_for(seed, "warehouse", "test", TEST_MAPS):
        env = NavigationEnv("warehouse")
        env.validation_seed = scenario
        result, _ = rollout(env)
        rows.append({"scenario_seed": scenario} | {k: result[k] for k in FIELDS[1:]})
    (path / f"{seed}_reactive.json").write_text(json.dumps({"seed": seed, "tests": {"deployed": rows}}),
                                                encoding="utf-8")
    return seed, "reactive"


def check(record, seed, name):
    """Reconcile one run with the protocol before it reaches the analysis."""
    arm, stages = ARMS[name], record["stages"]
    if (record["seed"], record["arm"]) != (seed, name) or [s["family"] for s in stages] != list(LIFETIME):
        raise ValueError(f"Wrong identity for {seed} {name}")
    if record["steps"] != BUDGET * len(LIFETIME) or sum(s["updates"] for s in stages) != record["updates"]:
        raise ValueError(f"Inconsistent totals for {seed} {name}")
    for i, stage in enumerate(stages):
        counts, worlds = stage["counts"], stage["maps_and_steps"]
        if (sum(counts.values()) != BUDGET or ("discovery" in counts) != arm.search or
                [w[0] for w in worlds] != list(seeds_for(seed, stage["family"], "train", len(worlds), i))):
            raise ValueError(f"Budget or map mismatch for {seed} {name}, stage {i}")
    # A scheduled update can land just after a catch-up, giving at most one extra.
    if arm.match_updates and record["updates"] - primitive_updates(len(LIFETIME) * (BUDGET - 12)) not in (0, 1):
        raise ValueError(f"Updates were not matched for {seed}")
    if not arm.execute and any(r["option_calls"] for r in record["tests"]["deployed"]):
        raise ValueError(f"Skill executed by {name}")


def load(path, seeds):
    table = []
    for seed in seeds:
        expected = list(seeds_for(seed, "warehouse", "test", TEST_MAPS))
        row = {"seed": seed}
        for name in (*ARMS, "reactive"):
            record = json.loads((path / f"{seed}_{name}.json").read_text(encoding="utf-8"))
            for mode, tests in record["tests"].items():
                if [r["scenario_seed"] for r in tests] != expected:
                    raise ValueError(f"Unmatched test maps for {seed} {name}")
                label = name if mode == "deployed" else f"{name}_masked"
                for key in ("success", "contacts", "option_calls"):
                    row[f"{label}_{key}"] = mean(r[key] for r in tests)
            if name == "reactive":
                continue
            check(record, seed, name)
            row[f"{name}_updates"] = record["updates"]
            row[f"{name}_search_steps"] = sum(s["counts"].get("guard", 0) + s["counts"].get("discovery", 0)
                                              for s in record["stages"])
            row[f"{name}_admitted"] = sum(bool(s["proposal"] and s["proposal"]["accepted"]) for s in record["stages"])
            row[f"{name}_exhausted"] = sum("exhausted" in str(s["proposal"]) + str(s["guard"])
                                           for s in record["stages"])
        table.append(row)
    return table


def interval(values, level=0.95):
    draws = np.random.default_rng(7294).choice(np.asarray(values), (20_000, len(values))).mean(axis=1)
    return tuple(float(x) for x in np.quantile(draws, [(1 - level) / 2, (1 + level) / 2]))


def report(path):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["development"] or manifest["seeds"] != list(MAIN_SEEDS):
        raise ValueError("A full main run is required")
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
    lines = ["# Why does skill discovery lose? Five arms under one step budget", "",
             f"{len(table)} fresh training seeds, {BUDGET * len(LIFETIME):,} simulator steps per learner and "
             f"{TEST_MAPS} warehouse return maps per seed. Simulation only.", "",
             "| Controller | Goals / attempts | Success | Contacts | Skill calls | Updates | Search steps | Skills admitted |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in (*ARMS, "reactive"):
        rate = average(f"{name}_success")
        training = ("— | — | —" if name == "reactive" else
                    f"{average(name + '_updates'):,.0f} | {average(name + '_search_steps'):,.0f} | "
                    f"{sum(row[name + '_admitted'] for row in table)}")
        lines.append(f"| {name} | {round(rate * total):,}/{total:,} | {rate:.1%} | {average(name + '_contacts'):.2f} | "
                     f"{average(name + '_option_calls'):.2f} | {training} |")
    lines += ["", "## Primary contrasts", "",
              "| Question | Contrast | Difference (pp) | 95% interval | Adjusted 98.33% interval | Resolved |",
              "|---|---|---:|---:|---:|---|"]
    results = {}
    for left, right, label in PRIMARY:
        values = difference(left, right)
        low, high = interval(values)
        wide = interval(values, 1 - 0.05 / len(PRIMARY))
        resolved = wide[0] > 0 or wide[1] < 0
        results[f"{left}-{right}"] = {"difference": mean(values), "ci95": (low, high), "adjusted": wide,
                                      "resolved": resolved}
        lines.append(f"| {label} | {left} − {right} | {mean(values):+.1f} | {low:+.1f} to {high:+.1f} | "
                     f"{wide[0]:+.1f} to {wide[1]:+.1f} | {'Yes' if resolved else 'No'} |")
    lines += ["", "## Secondary contrasts", "", "Unadjusted intervals.", "",
              "| Question | Contrast | Difference (pp) | 95% interval |", "|---|---|---:|---:|"]
    masks = tuple((name, f"{name}_masked", f"Skills enabled or masked, same {name} weights")
                  for name, arm in ARMS.items() if arm.execute)
    references = (("reactive", "primitive", "Hand-written controller against primitive learning"),)
    for left, right, label in (*SECONDARY, *masks, *references):
        values = difference(left, right)
        low, high = interval(values)
        results[f"{left}-{right}"] = {"difference": mean(values), "ci95": (low, high)}
        lines.append(f"| {label} | {left} − {right} | {mean(values):+.1f} | {low:+.1f} to {high:+.1f} |")
    exhausted = sum(row[f"{name}_exhausted"] for row in table for name in ARMS)
    lines += ["", "Intervals resample whole training seeds 20,000 times. An unresolved contrast is not evidence of "
              f"no effect. {exhausted} stages exhausted a search allowance. `reuse` changes both the replay data and "
              "the update count.", "",
              "[Protocol](../../MECHANISM.md) · [Seed table](seeds.csv) · [Contrasts](contrasts.json) · "
              "[Manifest](manifest.json)", ""]
    (path / "contrasts.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (path / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def digest():
    names = ["MECHANISM.md"] + [f"embodied/{m}.py" for m in
                                ("mechanism", "matched", "learning", "lifetime", "environment", "worlds", "physics")]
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
    args.path.mkdir(parents=True, exist_ok=False)
    manifest = {"seeds": seeds, "development": args.development, "arms": {k: asdict(v) for k, v in ARMS.items()},
                "steps_per_stage": BUDGET, "families": LIFETIME, "test_maps": TEST_MAPS, "workers": args.workers,
                "torch": str(torch.__version__), "numpy": np.__version__, "sha256_before_run": digest()}
    (args.path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    start, total = perf_counter(), len(seeds) * (len(ARMS) + 1)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(train_arm, seed, name, args.path) for seed in seeds for name in ARMS]
        jobs += [pool.submit(reactive_arm, seed, args.path) for seed in seeds]
        for done, job in enumerate(as_completed(jobs), 1):
            job.result()
            if done % 25 == 0 or done == total:
                print(f"{done}/{total} runs in {perf_counter() - start:.0f}s", flush=True)
    if digest() != manifest["sha256_before_run"]:
        raise RuntimeError("Protocol or code changed during the run")
    if not args.development:
        report(args.path)


if __name__ == "__main__":
    main()
