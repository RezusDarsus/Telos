"""Rebuild the recorded-study figures. Run python -m research.figures from the project root."""

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from math import isclose
from pathlib import Path
from statistics import mean

from robotics.report import interval

OUT = Path(__file__).resolve().parent / "figures"
RESULTS = OUT.parents[1] / "results"
BENCH = RESULTS / "scale-benchmark"
ABLATION = RESULTS / "scale-ablations"
REPLICATION = RESULTS / "embodied-replication"
GRID = range(300, 348)
CONTINUOUS = range(20, 25)
LABELS = {
    "A": "Standard RL",
    "B": "RL with priors",
    "C": "Evolutionary RL",
    "E-no-evolution": "Full agent, fixed skills",
    "D-local": "Fixed library + RL",
}
PAPER, INK, TEAL, SUB, LIGHT = "#FAFBF7", "#202A28", "#006B5E", "#51625C", "#D3DCD6"


def records(path):
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def insert(group, seed, value):
    if seed in group or not 0 <= value <= 1:
        raise ValueError(f"Duplicate seed or invalid probability at {seed}")
    group[seed] = value


def grid_data(folder, arms):
    groups = {arm: {} for arm in arms}
    for row in records(folder / "metrics.csv"):
        arm = row["arm"]
        prior = "none" if arm in {"A", "C"} else "50"
        if (arm not in groups or row["prior"] != prior or row["split"] != "unseen"
                or row["context"] != "all" or row["generation"] != "6"):
            continue
        success = float(row["success"])
        if (row["evaluated_worlds"] != "25" or not isclose(success * 25, round(success * 25))
                or row["twin_episodes"] != "1620"):
            raise ValueError(f"Unexpected grid budget or denominator for {arm} seed {row['seed']}")
        insert(groups[arm], int(row["seed"]), success)
    if any(set(g) != set(GRID) for g in groups.values()):
        raise ValueError(f"Expected each grid arm to contain seeds 300 through 347 in {folder}")
    return groups


def grid_summary():
    by_arm = grid_data(BENCH, ("E", "A", "B", "C", "D-local"))
    ablation = grid_data(ABLATION, ("E", "E-no-evolution"))
    if by_arm["E"] != ablation["E"]:
        raise ValueError("Full agent reference differs across the two campaigns")
    by_arm.update(ablation)
    rows = []
    for arm, label in LABELS.items():
        diffs = [by_arm["E"][i] - by_arm[arm][i] for i in GRID]
        values = interval(diffs)  # Identical seed order and resampling protocol to the original report.
        folder = ABLATION if arm == "E-no-evolution" else BENCH
        saved, = [r for r in records(folder / "paired-comparisons.csv")
                  if (r["arm"], r["reference"], r["prior"], r["split"], r["metric"])
                  == ("E", arm, "50", "unseen", "final_success")]
        if int(saved["paired_seeds"]) != len(GRID) or not all(
                isclose(float(saved[k]), v, abs_tol=1e-12)
                for k, v in zip(("difference", "ci95_low", "ci95_high"), values)):
            raise ValueError(f"Unreconciled paired comparison for {arm}")
        rows.append(dict(arm=arm, comparator=label, incorrect_priors="none" if arm in {"A", "C"} else "50%",
                         paired_seeds=len(GRID), trials_per_arm=25 * len(GRID),
                         full_goals=sum(round(25 * x) for x in by_arm["E"].values()),
                         comparator_goals=sum(round(25 * x) for x in by_arm[arm].values()),
                         full_minus_comparator_pp=100 * values[0], low_pp=100 * values[1], high_pp=100 * values[2]))
    return rows, by_arm


def warehouse_summary():
    groups = {name: {} for name in ("lifelong", "primitive", "reset", "frozen-prior")}
    for row in records(REPLICATION / "checkpoints.csv"):
        if row["stage"] == "5" and row["family"] == "unknown_planet":
            insert(groups[row["regime"]], int(row["seed"]), float(row["warehouse_success"]))
    if any(set(g) != set(CONTINUOUS) for g in groups.values()):
        raise ValueError("Expected exactly five matched warehouse seeds")
    rows = []
    for seed in CONTINUOUS:
        counts, scenarios = {}, None
        for name, group in groups.items():
            path = REPLICATION / f"{name}_s{seed}" / "evaluation.json"
            evaluation = json.loads(path.read_text(encoding="utf-8"))
            worlds = evaluation["5"]["warehouse"]
            ids = {w["scenario_seed"] for w in worlds}
            first_ids = {w["scenario_seed"] for w in evaluation["0"]["warehouse"]}
            if len(worlds) != 10 or len(ids) != 10 or first_ids != ids or scenarios not in (None, ids):
                raise ValueError(f"Unmatched warehouse scenarios in {path}")
            scenarios = ids
            counts[name] = sum(w["success"] for w in worlds)
            if counts[name] / 10 != group[seed]:
                raise ValueError(f"Recorded warehouse success disagrees with {path}")
        rows.append(dict(seed=seed, worlds=10, **counts,
                         lifelong_minus_primitive_pp=10 * (counts["lifelong"] - counts["primitive"])))
    return rows


def save_table(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def number(value, signed=False):
    rounded = Decimal(str(value)).quantize(Decimal(".1"), rounding=ROUND_HALF_UP)
    return (f"{rounded:+.1f}" if signed else f"{rounded:.1f}").replace("-", "−")


def panel(title, subtitle):
    # Figure coordinates are in a common 1200 by 600 layout for both panels.
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 6), facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1200), ylim=(600, 0))
    ax.set_axis_off()
    label(ax, 46, 53, title, 19, INK, bold=True)
    label(ax, 46, 95, subtitle, 11.5, SUB)
    return ax


def label(ax, x, y, text, size=11, color=INK, align="left", bold=False):
    ax.text(x, y, text, size=size, color=color, ha=align, va="center",
            weight="bold" if bold else "normal", fontfamily="DejaVu Sans")


def line(ax, x1, x2, y, color=LIGHT, width=0.8):
    ax.plot([x1, x2], [y, y], color=color, lw=width, solid_capstyle="butt")


def export(ax, name):
    for ext, metadata in (("png", {}), ("svg", {"Date": None}), ("pdf", {"CreationDate": None})):
        ax.figure.savefig(OUT / f"{name}.{ext}", dpi=160, metadata=metadata)


def grid_plot(rows):
    full = number(100 * rows[0]["full_goals"] / rows[0]["trials_per_arm"])
    ax = panel("The full agent beat standard RL but trailed fixed skills",
               f"Grid simulation   /   Unseen maps at generation 6   /   48 paired training seeds   /   Full agent success {full}%")
    for x, text, ha in [(46, "Comparator", "left"), (328, "Success", "right"),
                        (613, "Full agent minus comparator", "center"), (1154, "Difference [95% interval]", "right")]:
        label(ax, x, 157, text, 10.5, SUB, ha, True)
    line(ax, 46, 1154, 183)
    for tick in range(-15, 16, 5):
        x = 613 + tick * 15
        ax.vlines(x, 183, 467, color=SUB if tick == 0 else LIGHT, lw=1.2 if tick == 0 else .6)
        label(ax, x, 489, str(tick).replace("-", "−"), 10, SUB, "center")
    for index, row in enumerate(rows):
        y = 211 + 57 * index
        label(ax, 46, y, row["comparator"])
        label(ax, 328, y, number(100 * row["comparator_goals"] / row["trials_per_arm"]) + "%", align="right")
        point, low, high = (row[k] for k in ("full_minus_comparator_pp", "low_pp", "high_pp"))
        lo, hi = 613 + low * 15, 613 + high * 15
        line(ax, lo, hi, y, TEAL, 2)
        ax.vlines([lo, hi], y - 6, y + 6, color=TEAL, lw=1.3)
        ax.scatter(613 + point * 15, y, color=TEAL, s=64, zorder=3)
        label(ax, 1154, y, f"{number(point, True)}   [{number(low, True)}, {number(high, True)}]", 11, INK, "right")
    line(ax, 46, 1154, 517)
    label(ax, 46, 544, "Differences in percentage points. Positive values favor the full agent. Intervals use paired seed resampling.", 10.5, SUB)
    label(ax, 46, 571, "Standard and evolutionary RL received no priors. For the other agents, half of the supplied terrain beliefs were wrong.", 10.5, SUB)
    export(ax, "grid-comparison")


def warehouse_plot(rows):
    ax = panel("Warehouse return varied across the five seed pairs",
               "Continuous simulation   /   Ten original warehouse maps per seed   /   After the sixth training stage")
    for x, text, ha in [(46, "Seed", "left"), (455, "Warehouse return success", "center"),
                        (883, "With skills", "right"), (1035, "Primitives", "right"), (1154, "Gap", "right")]:
        label(ax, x, 150, text, 10.5, SUB, ha, True)
    line(ax, 46, 1154, 175)
    for tick in range(0, 101, 20):
        x = 155 + tick * 6
        ax.vlines(x, 175, 473, color=LIGHT, lw=.75)
        label(ax, x, 492, f"{tick}%", 10, SUB, "center")
    summary = {key: mean(r[key] for r in rows) for key in ("lifelong", "primitive", "lifelong_minus_primitive_pp")}
    for idx, row in enumerate([*rows, dict(seed="Mean", **summary)]):
        last = idx == len(rows)
        y = 199 + idx * 47 + 16 * last
        if last:
            line(ax, 46, 1154, y - 33)
        label(ax, 46, y, str(row["seed"]), bold=last)
        skills, primitives = (round(row[key] * 10) for key in ("lifelong", "primitive"))
        a, b = 155 + 6 * skills, 155 + 6 * primitives
        line(ax, a, b, y, "#93A49E", 2)
        ax.scatter(b, y, s=100, marker="s", edgecolor=INK, facecolor=PAPER, lw=1.6, zorder=3)
        ax.scatter(a, y, s=55 if a != b else 25, color=TEAL, zorder=4)
        label(ax, 883, y, f"{skills}%", 11, TEAL, "right", True)
        label(ax, 1035, y, f"{primitives}%", 11, INK, "right", last)
        gap = round(row["lifelong_minus_primitive_pp"])
        label(ax, 1154, y, (f"{gap:+d}" if gap else "0").replace("-", "−"), 11, INK, "right", last)
    line(ax, 46, 1154, 517)
    label(ax, 46, 544, "Circles show the learner with discovered skills. Squares show the primitive-only learner. Both retained experience.", 10.5, SUB)
    label(ax, 46, 571, "Gap in percentage points, skills minus primitives. The skill learner won one pair, tied one and lost three.", 10.5, SUB)
    export(ax, "warehouse-return")


def engine_summary():
    from embodied.validate_transfer import check_rows, summarize

    folder = RESULTS / "transfer-validation"
    episodes = json.loads((folder / "results.json").read_text(encoding="utf-8"))["episodes"]
    saved = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["regimes"]
    check_rows(episodes)
    rows = []
    for regime in ("lifelong", "primitive", "reactive"):
        summary = summarize([e for e in episodes if e["regime"] == regime])
        if summary != saved[regime]:
            raise ValueError(f"Unreconciled {regime} engine comparison")
        pairs = summary["pairs"]
        both = round(pairs * summary["fast_success"]) - summary["fast_only"]
        neither = pairs - both - summary["fast_only"] - summary["mujoco_only"]
        rows.append(dict(regime=regime, both=both, neither=neither, **summary))
    return rows


def engine_plot(rows):
    ax = panel("With learned skills, the engines disagreed in 43 of 125 pairs",
               "Cross-engine validation   /   One pair compares the same controller on the same map in both engines")
    for x, text, ha in [(46, "Controller", "left"), (307, "Fast", "right"), (416, "MuJoCo", "right"),
                        (594, "Fast only", "center"), (865, "MuJoCo only", "center"),
                        (1154, "Disagreement", "right")]:
        label(ax, x, 156, text, 10.5, SUB, ha, True)
    line(ax, 46, 1154, 182)
    center = 730
    for tick in range(-30, 31, 10):
        x = center + tick * 8.5
        ax.vlines(x, 182, 444, color=SUB if tick == 0 else LIGHT, lw=1.2 if tick == 0 else .65)
        label(ax, x, 465, f"{abs(tick)}%", 10, SUB, "center")
    for i, (name, row) in enumerate(zip(("With skills", "Primitives only", "Reactive"), rows)):
        y = 226 + i * 87
        label(ax, 46, y, name)
        for x, engine in ((307, "fast"), (416, "mujoco")):
            label(ax, x, y, f"{row[engine + '_success']:.1%}", align="right")
        for sign, key, color in [(-1, "fast_only", INK), (1, "mujoco_only", TEAL)]:
            proportion = row[key] / row["pairs"]
            end = center + sign * proportion * 850
            if proportion:
                line(ax, center, end, y, color, 13)
            label(ax, end + sign * 9, y, f"{proportion:.1%}", 10, color, "right" if sign < 0 else "left")
        label(ax, 1154, y, f"{row['disagreement']:.1%}", 12, INK, "right", True)
    line(ax, 46, 1154, 504)
    label(ax, 46, 537, "The two rate columns show success. Bars split disagreements by which engine reached the goal.", 10.5, SUB)
    label(ax, 46, 568, "All 25 maps were shared. Each learned regime reused five policies (125 pairs). One reactive controller ran 25 pairs.", 10.5, SUB)
    export(ax, "engine-agreement")


def matched_summary(folder):
    """Reconstruct goal counts and bootstrap the registered 46-pair contrast."""
    import numpy as np

    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    seeds = list(range(100, 146))
    rows = sorted(records(folder / "seeds.csv"), key=lambda r: int(r["seed"]))
    if (manifest["development"] or manifest["seeds"] != seeds or manifest["test_maps"] != 10
            or manifest["steps_per_stage"] != 1800 or [int(r["seed"]) for r in rows] != seeds):
        raise ValueError("Matched training requires all 46 main seed pairs and no development data")
    data = []
    for row in rows:
        counts = {}
        for name in ("lifelong", "primitive"):
            goals = float(row[name + "_success"]) * 10
            if not (0 <= goals <= 10 and isclose(goals, round(goals)) and int(row[name + "_steps"]) == 10800):
                raise ValueError(f"Wrong evaluation count or training budget at {row['seed']}")
            counts[name] = round(goals)
        gap = (counts["lifelong"] - counts["primitive"]) * 10
        if not isclose(gap, float(row["difference_pp"]), abs_tol=1e-10):
            raise ValueError(f"Paired difference disagrees with successes at {row['seed']}")
        data.append(dict(seed=int(row["seed"]), worlds=10, **counts, difference_pp=gap))
    gaps = [r["difference_pp"] for r in data]
    draws = np.random.default_rng(7294).choice(gaps, (20000, len(data))).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return data, mean(gaps), low, high


def matched_plot(rows, estimate, low, high):
    from collections import Counter

    frequencies = Counter(r["difference_pp"] for r in rows)
    ax = panel("Warehouse success under equal simulator budgets",
               "Continuous simulation   /   46 training pairs   /   10,800 training steps per policy   /   Ten return maps per pair")
    label(ax, 46, 150, "Success difference in percentage points, learned skills minus primitives", 11, INK, bold=True)
    label(ax, 1154, 150, "One dot per seed pair", 11, SUB, "right")
    line(ax, 46, 1154, 175)
    center = 600
    ax.vlines([center, center], [177, 390], [351, 432], color=SUB, lw=1)
    for tick in range(-60, 61, 10):
        x = center + tick * 8.55
        for i in range(frequencies[tick]):
            ax.scatter(x, 336 - i * 21, s=103, color=INK if tick <= 0 else TEAL, zorder=3)
        label(ax, x, 369, str(tick).replace("-", "−"), 10.5, SUB, "center")
    line(ax, 46, 1154, 351)
    xlow, xhigh = center + low * 8.55, center + high * 8.55
    line(ax, xlow, xhigh, 415, TEAL, 2.5)
    ax.vlines([xlow, xhigh], 407, 423, color=TEAL, lw=1.5)
    ax.scatter(center + estimate * 8.55, 415, marker="D", color=TEAL, s=85, zorder=3)
    label(ax, 46, 415, "Paired mean", 11, TEAL, bold=True)
    label(ax, 1154, 415, f"{number(estimate)} points    [95% interval {number(low)} to {number(high)}]",
          11.5, TEAL, "right", True)
    line(ax, 46, 1154, 455)
    a, b = (sum(r[field] for r in rows) for field in ("lifelong", "primitive"))
    wins = sum(r["difference_pp"] > 0 for r in rows)
    ties = frequencies[0]
    label(ax, 46, 489, f"Skills reached {a} of 460 goals. Primitives reached {b}. Skills led in {wins} pairs, tied in {ties} and trailed in {46-wins-ties}.", 11)
    label(ax, 46, 533, "Each pair used the same ten warehouse maps. The interval resamples whole training pairs 20,000 times.", 10.5, SUB)
    label(ax, 46, 561, "The skills budget includes search and validation. The primitive learner could use those steps for navigation.", 10.5, SUB)
    export(ax, "matched-training")


def main():
    import matplotlib
    matplotlib.rcParams.update({"svg.hashsalt": "zer-research", "pdf.fonttype": 42})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", action="store_true", help="Only rebuild the 46-pair matched training study.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.matched:
        data, estimate, low, high = matched_summary(RESULTS / "matched-training")
        save_table("matched-training.csv", data)
        matched_plot(data, estimate, low, high)
        print(f"46 matched training pairs. Difference {estimate:.2f} pp [{low:.2f}, {high:.2f}].")
        return
    rows, by_arm = grid_summary()
    warehouse = warehouse_summary()
    save_table("grid-comparison.csv", rows)
    save_table("grid-seeds.csv", [{"seed": i, **{arm: round(g[i]*25) for arm, g in by_arm.items()}} for i in GRID])
    save_table("warehouse-return.csv", warehouse)
    grid_plot(rows)
    warehouse_plot(warehouse)
    engines = engine_summary()
    save_table('engine-agreement.csv', engines)
    engine_plot(engines)
    print("Reconciled five paired grid comparisons, 20 warehouse policy evaluations and 275 engine pairs.")


if __name__ == "__main__":
    main()
