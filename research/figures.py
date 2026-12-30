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


# Two engine or learner colors, checked for color-vision separation on the figure background.
FIRST, SECOND = "#00897A", "#C2571A"
MINUS = "\u2212"


def seed_columns(folder):
    """Read a study's per-seed table as one list per column, with rates in percent."""
    rows = list(records(RESULTS / folder / "seeds.csv"))
    return {key: [float(row[key]) * (1 if key.endswith("_updates") else 100) for row in rows]
            for key in rows[0] if key != "seed"}


def summary(values):
    """Match the studies' bootstrap: 20,000 draws of whole seeds, NumPy seed 7294."""
    import numpy as np
    draws = np.random.default_rng(7294).choice(np.asarray(values), (20_000, len(values))).mean(axis=1)
    return (mean(values), *(float(x) for x in np.quantile(draws, [.025, .975])))


def gap(columns, left, right):
    return summary([a - b for a, b in zip(columns[left], columns[right])])


def estimate(values):
    return f"{number(values[0], True)}  [{number(values[1], True)}, {number(values[2], True)}]"


def mechanism_plot(columns):
    ax = panel("Matching learning updates recovers most of the loss",
               "Training simulator   /   80 training seeds   /   10,800 steps per learner   /   50 return maps per seed")
    arms = [("primitive", "Primitive only", "Never searches"),
            ("updates", "Discovery, updates matched", "Same search, extra replay updates"),
            ("reuse", "Discovery, search steps reused", "Search steps stored for learning"),
            ("shadow", "Search only", "Pays for search, never runs a skill"),
            ("discovery", "Discovery", "Search steps discarded")]
    for x, text, ha in [(46, "Learner", "left"), (690, "Warehouse return success", "center"),
                        (985, "Mean updates", "right"), (1154, "Success", "right")]:
        label(ax, x, 150, text, 10.5, SUB, ha, True)
    line(ax, 46, 1154, 175)
    def place(value):
        return 480 + (value - 15) * 14
    for tick in range(15, 46, 5):
        ax.vlines(place(tick), 175, 480, color=LIGHT, lw=.75)
        label(ax, place(tick), 499, f"{tick}%", 10, SUB, "center")
    table = []
    for index, (key, name, note) in enumerate(arms):
        y, (point, low, high) = 207 + 61 * index, summary(columns[f"{key}_success"])
        updates = mean(columns[f"{key}_updates"])
        label(ax, 46, y - 9, name, 11.5, INK, bold=True)
        label(ax, 46, y + 12, note, 9.5, SUB)
        line(ax, place(low), place(high), y, FIRST, 2)
        ax.scatter(place(point), y, color=FIRST, s=80, zorder=3)
        label(ax, 985, y, f"{updates:,.0f}", align="right")
        label(ax, 1154, y, f"{number(point)}%", align="right")
        table.append({"arm": key, "success": point, "low": low, "high": high, "updates": updates})
    line(ax, 46, 1154, 520)
    label(ax, 46, 545, "Bars are 95% intervals from resampling whole training seeds. Compare arms with the paired differences in the text.", 10.5, SUB)
    label(ax, 46, 572, f"The hand-written controller reached {number(mean(columns['reactive_success']))}% on the same maps.", 10.5, SUB)
    export(ax, "mechanism")
    return table


def tuning_plot(columns):
    ax = panel("Too many updates hurt both learners",
               "Training simulator   /   30 tuning seeds, used only to choose settings   /   50 return maps per seed")
    levels, table = (1, 2, 4, 8), []
    def height(value):
        return 465 - value * 4.1
    for scale, left, title in ((1, 100, "10,800 simulator steps"), (3, 670, "32,400 simulator steps")):
        label(ax, left, 192, title, 11.5, INK, bold=True)
        for tick in range(0, 61, 20):
            line(ax, left, left + 460, height(tick), LIGHT if tick else SUB, .8)
            label(ax, left - 10, height(tick), f"{tick}%", 10, SUB, "right")
        for shift, arm, color, marker in ((-7, "primitive", FIRST, "o"), (7, "reuse", SECOND, "s")):
            xs, ys = [], []
            for index, level in enumerate(levels):
                x, values = left + 55 + 117 * index + shift, summary(columns[f"{arm}_{scale}x_{level}u"])
                ax.vlines(x, height(values[2]), height(values[1]), color=color, lw=1.5)
                xs.append(x)
                ys.append(height(values[0]))
                table.append({"steps": scale, "updates": level, "arm": arm, "success": values[0],
                              "low": values[1], "high": values[2]})
            ax.plot(xs, ys, color=color, lw=2, zorder=3)
            ax.scatter(xs, ys, color=color, marker=marker, s=58, zorder=4, edgecolor=PAPER, lw=1)
        chosen = {1: 1, 3: 0}[scale]
        for index, level in enumerate(levels):
            label(ax, left + 55 + 117 * index, 486, f"{level}\u00d7", 11, INK, "center", index == chosen)
            if index == chosen:
                label(ax, left + 55 + 117 * index, 505, "chosen", 9.5, SUB, "center")
        label(ax, left + 230, 527, "Gradient updates per five steps", 10, SUB, "center")
    for x, color, marker, text in ((46, FIRST, "o", "Primitive only"), (220, SECOND, "s", "Discovery with reuse")):
        ax.plot([x, x + 26], [145, 145], color=color, lw=2)
        ax.scatter(x + 13, 145, color=color, marker=marker, s=58)
        label(ax, x + 36, 145, text, 11)
    line(ax, 46, 1154, 548)
    label(ax, 46, 573, "Bars are 95% seed intervals. Both learners make the same number of updates at each setting.", 10.5, SUB)
    export(ax, "tuning")
    return table


def transfer_plot(columns):
    ax = panel("Discovered skills lost ground in a second simulator",
               "400 training seeds   /   The same frozen policies and 50 new maps per seed in both simulators")
    for x, color, marker, text in ((46, FIRST, "o", "Training simulator"), (250, SECOND, "s", "MuJoCo")):
        ax.scatter(x + 7, 145, color=color, marker=marker, s=70)
        label(ax, x + 24, 145, text, 11)
    label(ax, 1154, 145, "Difference [95% interval]", 10.5, SUB, "right", True)
    line(ax, 46, 1154, 172)
    def place(value):
        return 720 + value * 24
    for tick in range(-10, 6, 5):
        ax.vlines(place(tick), 172, 480, color=SUB if tick == 0 else LIGHT, lw=1.2 if tick == 0 else .75)
        label(ax, place(tick), 499, str(tick).replace("-", MINUS), 10, SUB, "center")
    table = []
    contrasts = [("reuse", "primitive", scale, "Discovery vs primitive only") for scale in ("1x_2u", "3x_1u")]
    contrasts += [("reuse", "unused", scale, "Running vs never running skills") for scale in ("1x_2u", "3x_1u")]
    for index, (left, right, scale, name) in enumerate(contrasts):
        y = 210 + 76 * index
        label(ax, 46, y - 9, name, 11.5, INK, bold=True)
        label(ax, 46, y + 12, "10,800 steps" if scale[0] == "1" else "32,400 steps", 9.5, SUB)
        for offset, engine, color, marker in ((-12, "fast", FIRST, "o"), (12, "mujoco", SECOND, "s")):
            values = gap(columns, f"{engine}_{left}_{scale}_success", f"{engine}_{right}_{scale}_success")
            line(ax, place(values[1]), place(values[2]), y + offset, color, 2)
            ax.scatter(place(values[0]), y + offset, color=color, marker=marker, s=70, zorder=3)
            label(ax, 1154, y + offset, estimate(values), 10.5, INK, "right")
            table.append({"contrast": f"{left}-{right}", "steps": scale[0], "engine": engine,
                          "difference_pp": values[0], "low_pp": values[1], "high_pp": values[2]})
    line(ax, 46, 1154, 520)
    label(ax, 46, 545, "Differences in success, percentage points. Left of zero, the first-named learner did worse.", 10.5, SUB)
    label(ax, 46, 572, "Intervals resample whole training seeds. All arms at one budget make the same number of updates.", 10.5, SUB)
    export(ax, "transfer")
    return table


def retest_plot(columns):
    ax = panel("What the corrected physics reading changed in MuJoCo",
               "400 training seeds   /   The same frozen policies and maps, with the old and the corrected reading")
    for x, color, marker, text in ((46, FIRST, "o", "Original reading"), (250, SECOND, "s", "Corrected reading")):
        ax.scatter(x + 7, 145, color=color, marker=marker, s=70)
        label(ax, x + 24, 145, text, 11)
    label(ax, 1154, 145, "Difference [95% interval]", 10.5, SUB, "right", True)
    line(ax, 46, 1154, 172)
    def place(value):
        return 720 + value * 24
    for tick in range(-10, 6, 5):
        ax.vlines(place(tick), 172, 480, color=SUB if tick == 0 else LIGHT, lw=1.2 if tick == 0 else .75)
        label(ax, place(tick), 499, str(tick).replace("-", MINUS), 10, SUB, "center")
    table = []
    contrasts = [("primitive_{}", scale, "Discovery vs primitive only") for scale in ("1x_2u", "3x_1u")]
    contrasts += [("reuse_{}_off", scale, "Same policies, skills on vs off") for scale in ("1x_2u", "3x_1u")]
    for index, (right, scale, name) in enumerate(contrasts):
        y = 210 + 76 * index
        label(ax, 46, y - 9, name, 11.5, INK, bold=True)
        label(ax, 46, y + 12, "10,800 steps" if scale[0] == "1" else "32,400 steps", 9.5, SUB)
        for offset, condition, color, marker in ((-12, "original_mujoco", FIRST, "o"), (12, "corrected", SECOND, "s")):
            values = gap(columns, f"{condition}_reuse_{scale}", f"{condition}_{right.format(scale)}")
            line(ax, place(values[1]), place(values[2]), y + offset, color, 2)
            ax.scatter(place(values[0]), y + offset, color=color, marker=marker, s=70, zorder=3)
            label(ax, 1154, y + offset, estimate(values), 10.5, INK, "right")
            table.append({"contrast": name, "steps": scale[0], "reading": condition,
                          "difference_pp": values[0], "low_pp": values[1], "high_pp": values[2]})
    line(ax, 46, 1154, 520)
    label(ax, 46, 545, "Differences in success, percentage points. Left of zero, discovery or running skills did worse.", 10.5, SUB)
    label(ax, 46, 572, "Intervals resample whole training seeds. Planned after the original MuJoCo results were known.", 10.5, SUB)
    export(ax, "retest")
    return table


def diagnosis_plot(columns):
    import numpy as np
    ax = panel("Shortening skills removed most of their cost in MuJoCo",
               "400 training seeds   /   The same discovery policies and maps, each compared with its skills switched off")
    for x, color, marker, text in ((46, FIRST, "o", "10,800 steps"), (250, SECOND, "s", "32,400 steps")):
        ax.scatter(x + 7, 145, color=color, marker=marker, s=70)
        label(ax, x + 24, 145, text, 11)
    label(ax, 1154, 145, "Effect of skills [95% interval]", 10.5, SUB, "right", True)
    line(ax, 46, 1154, 172)
    def place(value):
        return 690 + value * 48
    for tick in range(-4, 5, 2):
        ax.vlines(place(tick), 172, 480, color=SUB if tick == 0 else LIGHT, lw=1.2 if tick == 0 else .75)
        label(ax, place(tick), 499, str(tick).replace("-", MINUS), 10, SUB, "center")
    rows = [("original_fast", "original_fast", "Training simulator", "Original condition"),
            ("quickened", "quickened", "Training simulator, faster robot", "MuJoCo's speed"),
            ("original_mujoco", "original_mujoco", "MuJoCo", "Original condition"),
            ("slowed", "slowed", "MuJoCo, slower robot", "The training simulator's speed"),
            ("front_mujoco", "original_mujoco", "MuJoCo, skills can stop", "Close to an obstacle"),
            ("every_mujoco", "original_mujoco", "MuJoCo, skills cut short", "After every command")]
    table = []
    for index, (condition, base, name, note) in enumerate(rows):
        y = 200 + 51 * index
        label(ax, 46, y - 8, name, 11.5, INK, bold=True)
        label(ax, 46, y + 11, note, 9.5, SUB)
        for offset, scale, color, marker in ((-9, "1x_2u", FIRST, "o"), (9, "3x_1u", SECOND, "s")):
            left, right = (np.array(columns[name]) for name in (f"{condition}:reuse_{scale}", f"{base}:reuse_{scale}_off"))
            values = (float((left - right).mean()), *summary(list(left - right))[1:])  # Rounds ties as the report does.
            line(ax, place(values[1]), place(values[2]), y + offset, color, 2)
            ax.scatter(place(values[0]), y + offset, color=color, marker=marker, s=60, zorder=3)
            point, low, high = (f"{v:+.1f}".replace("-", MINUS) for v in values)
            label(ax, 1154, y + offset, f"{point}  [{low}, {high}]", 10.5, INK, "right")
            table.append({"condition": condition, "steps": scale[0], "difference_pp": values[0],
                          "low_pp": values[1], "high_pp": values[2]})
    line(ax, 46, 1154, 520)
    label(ax, 46, 545, "Differences in success, percentage points. Left of zero, running skills did worse than not running them.", 10.5, SUB)
    label(ax, 46, 572, "Intervals resample whole training seeds. Planned after the original MuJoCo results were known.", 10.5, SUB)
    export(ax, "diagnosis")
    return table


def repeat_plot(columns):
    import numpy as np
    ax = panel("Two given skills did better than a search for skills",
               "400 new training seeds   /   The same frozen policies and 50 new maps per seed in both simulators")
    for x, color, marker, text in ((46, FIRST, "o", "Training simulator"), (250, SECOND, "s", "MuJoCo")):
        ax.scatter(x + 7, 145, color=color, marker=marker, s=70)
        label(ax, x + 24, 145, text, 11)
    label(ax, 1154, 145, "Difference [95% interval]", 10.5, SUB, "right", True)
    line(ax, 46, 1154, 172)
    def place(value):
        return 610 + value * 23
    for tick in range(-10, 16, 5):
        ax.vlines(place(tick), 172, 480, color=SUB if tick == 0 else LIGHT, lw=1.2 if tick == 0 else .75)
        label(ax, place(tick), 499, str(tick).replace("-", MINUS), 10, SUB, "center")
    rows = [(left, right, name, scale) for left, right, name in (
        ("given", "reuse", "Given repeats vs discovery"), ("given", "primitive", "Given repeats vs primitive only"),
        ("reuse", "primitive", "Discovery vs primitive only")) for scale in ("1x_2u", "3x_1u")]
    table = []
    for index, (left, right, name, scale) in enumerate(rows):
        y = 200 + 51 * index
        label(ax, 46, y - 8, name, 11.5, INK, bold=True)
        label(ax, 46, y + 11, "10,800 steps" if scale[0] == "1" else "32,400 steps", 9.5, SUB)
        for offset, engine, color, marker in ((-9, "fast", FIRST, "o"), (9, "mujoco", SECOND, "s")):
            first, second = (np.array(columns[f"{engine}:{arm}_{scale}"]) for arm in (left, right))
            values = (float((first - second).mean()), *summary(list(first - second))[1:])  # Rounds ties as the report does.
            line(ax, place(values[1]), place(values[2]), y + offset, color, 2)
            ax.scatter(place(values[0]), y + offset, color=color, marker=marker, s=60, zorder=3)
            point, low, high = (f"{v:+.1f}".replace("-", MINUS) for v in values)
            label(ax, 1154, y + offset, f"{point}  [{low}, {high}]", 10.5, INK, "right")
            table.append({"contrast": f"{left}-{right}", "steps": scale[0], "engine": engine,
                          "difference_pp": values[0], "low_pp": values[1], "high_pp": values[2]})
    line(ax, 46, 1154, 520)
    label(ax, 46, 545, "Differences in success, percentage points. Left of zero, the first-named learner did worse.", 10.5, SUB)
    label(ax, 46, 572, "Intervals resample whole training seeds. All arms at one budget make the same number of updates.", 10.5, SUB)
    export(ax, "repeat")
    return table


def main():
    import matplotlib
    matplotlib.rcParams.update({"svg.hashsalt": "zer-research", "pdf.fonttype": 42})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", action="store_true", help="Only rebuild the 46-pair matched training study.")
    parser.add_argument("--fairness", action="store_true", help="Only rebuild the five-arm, tuning, transfer, retest, diagnosis and repeat figures.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.matched:
        data, estimate, low, high = matched_summary(RESULTS / "matched-training")
        save_table("matched-training.csv", data)
        matched_plot(data, estimate, low, high)
        print(f"46 matched training pairs. Difference {estimate:.2f} pp [{low:.2f}, {high:.2f}].")
        return
    if args.fairness:
        save_table("mechanism.csv", mechanism_plot(seed_columns("mechanism")))
        save_table("tuning.csv", tuning_plot(seed_columns("tuning")))
        save_table("transfer.csv", transfer_plot(seed_columns("crosscheck")))
        save_table("retest.csv", retest_plot(seed_columns("retest")))
        save_table("diagnosis.csv", diagnosis_plot(seed_columns("diagnosis")))
        save_table("repeat.csv", repeat_plot(seed_columns("repeat")))
        print("Rebuilt the five-arm, tuning, transfer, retest, diagnosis and repeat figures from per-seed tables.")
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
