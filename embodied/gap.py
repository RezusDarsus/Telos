"""Where discovery's remaining gap comes from, and the reverse update test. See GAP.md."""

import argparse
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

from . import mechanism, tuning
from .crosscheck import ENGINES, MAPS, maps_for, restore
from .diagnosis import RECORDED, columns, drive
from .final import SETTINGS
from .lifetime import LIFETIME, seeds_for
from .matched import BUDGET, BudgetLearner
from .mechanism import FIELDS, ROOT, TEST_MAPS, interval
from .repeat import write
from .tuning import ASSAY, Arm, ScheduledLearner, label, prepare

SAVED_SEEDS, NEW_SEEDS = tuple(range(600, 1000)), tuple(range(1000, 1400))
REVERSE_SEEDS = tuple(range(1400, 1800))
TRAINED = {"unused": NEW_SEEDS, "discard": SAVED_SEEDS + NEW_SEEDS}
ARMS = {"primitive": Arm(search=False, execute=False), "unused": Arm(execute=False), "discard": Arm(execute=False)}
REVERSE = ("primitive", "shadow", "fewer")
REVERSE_ARMS = mechanism.ARMS | {"fewer": mechanism.Arm(search=False, execute=False)}
CHECK_SEEDS, REVERSE_CHECK_SEEDS = (600, 866), (200, 279)
PRACTICE = BUDGET - ASSAY
MINOR = 2.5
SOURCES = ("results/crosscheck/seeds.csv", "results/diagnosis/seeds.csv", "results/repeat/seeds.csv")


class DiscardLearner(ScheduledLearner):
    """Pays for the search and keeps the update schedule, but learns nothing from the search steps."""

    def store(self, log, primitives_only):
        pass


def fewer_learner(targets):
    class FewerLearner(BudgetLearner):
        """A primitive learner held to a given number of updates per stage, spread evenly over its practice."""

        def train(self):
            # Every decision of a primitive learner is one practice step, and each stage has the same number.
            stage, step = divmod(self.decisions - 1, PRACTICE)
            if self.updates < sum(targets[:stage]) + targets[stage] * (step + 1) / PRACTICE:
                super().train()
    return FewerLearner


def train(seed, name, scale, level, path):
    learner = DiscardLearner if name == "discard" else ScheduledLearner
    with patch.dict(tuning.ARMS, ARMS), patch.object(tuning, "ScheduledLearner", learner):
        return tuning.train_run(seed, name, scale, level, path)


def test(seed, key, path):
    agent, hint = restore(path, seed, key)
    return {name: columns([drive(engine, "warehouse", m, hint, agent, False) for m in maps_for(seed)])
            for name, engine in ENGINES.items()}


def run(seed, name, scale, level, path):
    """Train and test one learner of part A. The test record is written last, so its presence means the run finished."""
    torch.set_num_threads(1)
    key = label(name, scale, level)
    if not (path / f"{seed}_{key}.json").exists():
        train(seed, name, scale, level, path)
    write(path / f"{seed}_{key}_tests.json", {"seed": seed, "arm": name, "tests": test(seed, key, path)})


def reverse(seed, path):
    """Train and test the three learners of part B for one seed. The limited learner needs its partner's update counts."""
    targets = None
    for name in REVERSE:
        learner = fewer_learner(targets) if name == "fewer" else BudgetLearner
        if not (path / f"{seed}_{name}.json").exists():
            with TemporaryDirectory(dir=path) as folder, patch.dict(mechanism.ARMS, REVERSE_ARMS), \
                    patch.object(mechanism, "BudgetLearner", learner):
                mechanism.train_arm(seed, name, Path(folder))
                for suffix in ("pt", "json"):
                    (Path(folder) / f"{seed}_{name}.{suffix}").replace(path / f"{seed}_{name}.{suffix}")
        if name == "shadow":
            targets = stage_updates(json.loads((path / f"{seed}_shadow.json").read_text(encoding="utf-8")))


def stage_updates(record):
    return [stage["updates"] for stage in record["stages"]]


def untimed(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["training_seconds"]
    return record


def reproduces(seed, name, scale, level):
    """Retrain a saved learner of part A and compare its training record and its tests in both simulators."""
    torch.set_num_threads(1)
    key = label(name, scale, level)
    with TemporaryDirectory() as folder:
        train(seed, name, scale, level, Path(folder))
        same = untimed(Path(folder) / f"{seed}_{key}.json") == untimed(ROOT / f"results/final/{seed}_{key}.json")
        tests = test(seed, key, Path(folder))
    saved = json.loads((ROOT / f"results/crosscheck/{seed}.json").read_text(encoding="utf-8"))["tests"]
    for engine in ENGINES:
        rows = saved[engine][key]
        same &= [r["scenario_seed"] for r in rows] == list(maps_for(seed))
        same &= all(tests[engine][f] == [int(r[f]) for r in rows] for f in FIELDS[1:])
    if not same:
        raise RuntimeError(f"Seed {seed} {key} no longer reproduces its saved records")


def reverse_reproduces(seed, name):
    with TemporaryDirectory() as folder:
        mechanism.train_arm(seed, name, Path(folder))
        if untimed(Path(folder) / f"{seed}_{name}.json") != untimed(ROOT / f"results/mechanism/{seed}_{name}.json"):
            raise RuntimeError(f"Seed {seed} {name} no longer reproduces its saved record")


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return {int(row["seed"]): row for row in csv.DictReader(stream)}


def load(path):
    """One row per seed of part A: success of every learner with single commands, from saved and new tests."""
    crosscheck, diagnosis, repeat = map(read_csv, SOURCES)
    table = []
    for seed in SAVED_SEEDS + NEW_SEEDS:
        row = {"seed": seed}
        for setting in SETTINGS:
            for engine in ENGINES:
                primitive, reuse, unused = (label(name, *setting) for name in ("primitive", "reuse", "unused"))
                if seed in crosscheck:
                    row[f"{engine}:{primitive}"] = float(crosscheck[seed][f"{engine}_{primitive}_success"])
                    row[f"{engine}:{unused}"] = float(crosscheck[seed][f"{engine}_{unused}_success"])
                    row[f"{engine}:{reuse}_off"] = float(diagnosis[seed][f"original_{engine}:{reuse}_off"])
                else:
                    row[f"{engine}:{primitive}"] = float(repeat[seed][f"{engine}:{primitive}"])
                    row[f"{engine}:{reuse}_off"] = float(repeat[seed][f"{engine}:{reuse}_off"])
            for name, seeds in TRAINED.items():
                if seed not in seeds:
                    continue
                key = label(name, *setting)
                with patch.dict(tuning.ARMS, ARMS):
                    tuning.check(json.loads((path / f"{seed}_{key}.json").read_text(encoding="utf-8")), seed, name, *setting)
                record = json.loads((path / f"{seed}_{key}_tests.json").read_text(encoding="utf-8"))
                if (record["seed"], record["arm"], set(record["tests"])) != (seed, name, set(ENGINES)):
                    raise ValueError(f"Wrong record for {seed} {key}")
                for engine, data in record["tests"].items():
                    if set(data) != set(RECORDED) or any(len(v) != MAPS for v in data.values()) or any(data["option_calls"]):
                        raise ValueError(f"Incomplete record or skill use for {seed} {key}")
                    row[f"{engine}:{key}"] = mean(data["success"])
        table.append(row)
    return table


def load_reverse(path, seeds=REVERSE_SEEDS):
    table = []
    for seed in seeds:
        row, records = {"seed": seed}, {}
        for name in REVERSE:
            record = records[name] = json.loads((path / f"{seed}_{name}.json").read_text(encoding="utf-8"))
            with patch.dict(mechanism.ARMS, REVERSE_ARMS):
                mechanism.check(record, seed, name)
            tests = record["tests"]["deployed"]
            if [r["scenario_seed"] for r in tests] != list(seeds_for(seed, "warehouse", "test", TEST_MAPS)):
                raise ValueError(f"Wrong test maps for {seed} {name}")
            row[f"{name}_success"], row[f"{name}_updates"] = mean(r["success"] for r in tests), record["updates"]
        if stage_updates(records["fewer"]) != stage_updates(records["shadow"]):
            raise ValueError(f"Updates were not matched for {seed}")
        table.append(row)
    return table


def clear_loss(wide):
    return wide[1] < 0


def minor(wide):
    return -MINOR < wide[0] and wide[1] < MINOR


def reading(first, second, names):
    """The planned readings for a pair of contrasts, from their adjusted intervals."""
    if clear_loss(first) and clear_loss(second):
        return names[2]
    if clear_loss(first) and minor(second):
        return names[0]
    if clear_loss(second) and first[0] <= 0 <= first[1]:
        return names[1]
    return "Unresolved"


SOURCE = ("The gap comes from searching", "The gap comes from training with skills",
          "Searching and training with skills both contribute")
COST = ("Lost practice accounts for the cost of searching", "The stored search steps account for the cost of searching",
        "Lost practice and the stored steps both contribute")
CONTRASTS = {"A1": ("unused", "primitive", NEW_SEEDS), "A2": ("reuse", "unused", NEW_SEEDS),
             "A3": ("discard", "primitive", SAVED_SEEDS + NEW_SEEDS), "A4": ("unused", "discard", SAVED_SEEDS + NEW_SEEDS)}


def differences(table, engine, left, right, settings=SETTINGS, seeds=None):
    """Paired differences in points, averaged over the given budgets within each seed."""
    def column(row, name, setting):
        return row[f"{engine}:{label(name, *setting)}{'_off' * (name == 'reuse')}"]
    return np.array([100 * mean(column(row, left, s) - column(row, right, s) for s in settings)
                     for row in table if seeds is None or row["seed"] in seeds])


def share(table):
    """Part of the search-only loss that lost updates alone reproduce, with a bootstrap interval over seeds."""
    values = np.array([[100 * (r[f"{n}_success"] - r["primitive_success"]) for n in ("fewer", "shadow")] for r in table])
    draws = values[np.random.default_rng(7294).integers(0, len(values), (20_000, len(values)))].mean(axis=1)
    point = values.mean(axis=0)
    return point[0] / point[1], tuple(float(x) for x in np.quantile(draws[:, 0] / draws[:, 1], [.025, .975]))


def save_table(path, table):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[-1]), restval="")
        writer.writeheader()
        writer.writerows(table)


def report(path):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["development"] or not (path / "reproduced.json").exists():
        raise ValueError("The full main run is required")
    table, back = load(path), load_reverse(path)
    save_table(path / "seeds.csv", table)
    save_table(path / "reverse.csv", back)
    results = {}

    def span(pair):
        return f"{pair[0]:+.1f} to {pair[1]:+.1f}"

    def row(key, name, values, wide_level=None):
        plain = interval(values)
        results[key] = {"difference": float(values.mean()), "ci95": plain, "seeds": len(values), "sd": float(values.std(ddof=1))}
        cells = [name, str(len(values)), f"{values.mean():+.1f}", span(plain)]
        if wide_level:
            results[key]["adjusted"] = interval(values, wide_level)
            cells.append(span(results[key]["adjusted"]))
        return f"| {' | '.join(cells)} |"

    lines = ["# Where does the remaining gap come from?", "",
             f"All tests use single commands only, on {MAPS} warehouse maps per seed. Differences are in percentage points "
             "of success. Simulation only.", "", "## Part A. Primary contrasts, MuJoCo, mean of both budgets", "",
             "| Contrast | Seeds | Difference | 95% interval | Adjusted 98.75% |", "|---|---:|---:|---:|---:|"]
    for key, (left, right, seeds) in CONTRASTS.items():
        lines.append(row(key, f"{key}: {left} − {right}", differences(table, "mujoco", left, right, seeds=seeds), 1 - .05 / 4))
    wide = {key: results[key]["adjusted"] for key in CONTRASTS}
    results["source"], results["cost"] = reading(wide["A1"], wide["A2"], SOURCE), reading(wide["A3"], wide["A4"], COST)
    lines += ["", f"- A1 and A2: **{results['source']}**.", f"- A3 and A4: **{results['cost']}**.", "",
              "## Part A. Secondary contrasts, unadjusted", "",
              "| Contrast | Seeds | Difference | 95% interval |", "|---|---:|---:|---:|"]
    everyone = SAVED_SEEDS + NEW_SEEDS
    for key, (left, right, seeds) in CONTRASTS.items():
        for engine in ENGINES:
            for scope, settings in [("mean", SETTINGS)] + [(f"{s[0]}x", (s,)) for s in SETTINGS]:
                for chosen in dict.fromkeys((seeds, everyone)):
                    if (engine, scope, chosen) != ("mujoco", "mean", seeds):
                        lines.append(row(f"{key}:{engine}@{scope}:{len(chosen)}", f"{key}, {engine}, {scope}",
                                         differences(table, engine, left, right, settings, chosen)))
        change = differences(table, "mujoco", left, right) - differences(table, "fast", left, right)
        lines.append(row(f"{key}:mujoco-fast", f"{key}, MuJoCo minus training simulator", change))
    lines += ["", "## Success rates over all 800 seeds", "", "| Learner | Steps | Training simulator | MuJoCo |", "|---|---|---:|---:|"]
    for name in ("primitive", "reuse", "unused", "discard"):
        for setting in SETTINGS:
            key = label(name, *setting) + "_off" * (name == "reuse")
            results[f"rate:{key}"] = rates = {e: 100 * mean(r[f"{e}:{key}"] for r in table) for e in ENGINES}
            lines.append(f"| {name}{', skills off' * (name == 'reuse')} | {setting[0]}× | {rates['fast']:.1f}% | {rates['mujoco']:.1f}% |")
    lines += ["", "## Part B. The reverse test", "", f"{len(back)} new training seeds, training simulator.", "",
              "| Learner | Success | Mean updates |", "|---|---:|---:|"]
    for name in REVERSE:
        results[f"reverse:{name}"] = {k: mean(r[f"{name}_{k}"] for r in back) for k in ("success", "updates")}
        lines.append(f"| {name} | {results[f'reverse:{name}']['success']:.1%} | {results[f'reverse:{name}']['updates']:,.0f} |")
    lines += ["", "| Contrast | Seeds | Difference | 95% interval | Adjusted 97.5% |", "|---|---:|---:|---:|---:|"]

    def gap(left, right):
        return np.array([100 * (r[f"{left}_success"] - r[f"{right}_success"]) for r in back])
    lines += [row("B1", "B1: fewer − primitive", gap("fewer", "primitive"), 1 - .05 / 2),
              row("B2", "B2: shadow − fewer", gap("shadow", "fewer"), 1 - .05 / 2)]
    whole = row("shadow-primitive", "shadow − primitive (unadjusted)", gap("shadow", "primitive"))
    lines += [whole + " — |", ""]
    if results["shadow-primitive"]["ci95"][1] < 0:
        point, (low, high) = share(back)
        results["share"] = {"share": float(point), "ci95": (low, high)}
        lines += [f"Lost updates alone reproduced {point:.0%} of the search-only loss (95% interval {low:.0%} to {high:.0%}).", ""]
    lines += ["Intervals resample whole training seeds 20,000 times. Unresolved is not evidence of no effect.", "",
              "[Protocol](../../GAP.md) · [Seeds, part A](seeds.csv) · [Seeds, part B](reverse.csv) · "
              "[Contrasts](contrasts.json) · [Manifest](manifest.json)", ""]
    (path / "contrasts.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (path / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def digest():
    names = ["GAP.md", "FINAL.md", "TUNING.md", "MECHANISM.md", *SOURCES] + [f"embodied/{m}.py" for m in (
        "gap", "repeat", "diagnosis", "retest", "crosscheck", "final", "tuning", "mechanism", "matched", "learning",
        "lifetime", "environment", "worlds", "physics")]
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def execute(pool, calls, path, start):
    """Run every call. One that fails is repeated later with the same code and noted, at most twice."""
    for attempt in range(3):
        jobs, failed = {pool.submit(*call): call for call in calls}, []
        for done, job in enumerate(as_completed(jobs), 1):
            if error := job.exception():
                failed.append(jobs[job])
                with (path / "failures.log").open("a", encoding="utf-8") as log:
                    log.write(f"{jobs[job][0].__name__} {jobs[job][1:-1]}: {type(error).__name__} {str(error)[:200]}\n")
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} jobs in {perf_counter() - start:.0f}s, {len(failed)} to repeat", flush=True)
        if not failed:
            return
        calls = failed
    raise RuntimeError(f"{len(calls)} jobs failed three times. See failures.log")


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
    trained = {name: (96,) for name in TRAINED} if args.development else TRAINED
    backward = (97,) if args.development else REVERSE_SEEDS
    before = digest()
    prepare(args.path, {"development": args.development, "trained": trained, "reverse_seeds": backward,
                        "arms": {k: asdict(v) for k, v in ARMS.items()}, "reverse_arms": REVERSE, "settings": SETTINGS,
                        "families": LIFETIME, "maps": MAPS, "check_seeds": [CHECK_SEEDS, REVERSE_CHECK_SEEDS],
                        "torch": str(torch.__version__), "numpy": np.__version__, "mujoco": mujoco.__version__,
                        "sha256_before_run": before})
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if not args.development and not (args.path / "reproduced.json").exists():
            checks = [pool.submit(reproduces, seed, name, *setting) for setting in reversed(SETTINGS)
                      for seed in CHECK_SEEDS for name in ("primitive", "unused")]
            checks += [pool.submit(reverse_reproduces, seed, name) for seed in REVERSE_CHECK_SEEDS
                       for name in ("primitive", "shadow")]
            for job in checks:
                job.result()
            (args.path / "reproduced.json").write_text(json.dumps([CHECK_SEEDS, REVERSE_CHECK_SEEDS]), encoding="utf-8")
            print(f"Saved learners reproduced in {perf_counter() - start:.0f}s", flush=True)
        # Long runs go first so that workers finish together.
        calls = [(run, seed, name, *setting, args.path) for setting in reversed(SETTINGS)
                 for name, seeds in trained.items() for seed in seeds
                 if not (args.path / f"{seed}_{label(name, *setting)}_tests.json").exists()]
        calls += [(reverse, seed, args.path) for seed in backward if not (args.path / f"{seed}_fewer.json").exists()]
        execute(pool, calls, args.path, start)
    if digest() != before:
        raise RuntimeError("Protocol or code changed during the run")
    if not args.development:
        report(args.path)


if __name__ == "__main__":
    main()
