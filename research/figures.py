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
# Two colors that stay distinct with color-vision deficiency. Marker shape repeats the distinction for gray prints.
FIRST, SECOND, GRID_LINE = "#0072B2", "#D55E00", "0.85"
MINUS = "\u2212"
COLUMN = 5.5  # Text width of the paper in inches, so figure text prints at its true size.
STYLE = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
         "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
         "ytick.major.size": 2.5, "lines.linewidth": 1, "lines.markersize": 4, "legend.frameon": False,
         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
         "svg.hashsalt": "zer-research", "pdf.fonttype": 42}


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


def axes(height, columns=1, **options):
    """A figure at the paper's text width with one row of axes."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(COLUMN, height), layout="constrained")
    return fig, fig.subplots(1, columns, squeeze=False, **options)[0]


def intervals(ax, rows, series, zero=True):
    """Points with 95% intervals. Rows run downward, and each series holds one (mean, low, high) per row."""
    spread = 0.15 if len(series) == 2 else 0
    for index, values in enumerate(series):
        points, lows, highs = zip(*values)
        ax.errorbar(points, [row + (2 * index - 1) * spread for row in range(len(rows))],
                    xerr=[[p - low for p, low in zip(points, lows)], [high - p for p, high in zip(points, highs)]],
                    fmt="os"[index], color=(FIRST, SECOND)[index], capsize=2, elinewidth=1, capthick=0.8)
    if zero:
        ax.axvline(0, color="0.4", lw=0.7, zorder=0)
    ax.grid(axis="x", color=GRID_LINE, lw=0.4)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)


def key(fig, names):
    """One legend above the axes."""
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=c, marker=m) for c, m in zip((FIRST, SECOND), "os")], names,
               loc="outside upper center", ncols=2)


def export(fig, name):
    for ext, metadata in (("png", {}), ("svg", {"Date": None}), ("pdf", {"CreationDate": None})):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, metadata=metadata)


def grid_plot(rows):
    fig, (ax,) = axes(1.9)
    intervals(ax, [row["comparator"] for row in rows],
              [[(row["full_minus_comparator_pp"], row["low_pp"], row["high_pp"]) for row in rows]])
    ax.set_xlabel("Difference in success, full agent minus comparator (percentage points)")
    export(fig, "grid-comparison")


def warehouse_plot(rows):
    fig, (ax,) = axes(2.1)
    seeds = range(len(rows))
    for shift, name, arm, color in ((-.19, "Discovered skills", "lifelong", FIRST),
                                    (.19, "Primitive actions", "primitive", SECOND)):
        ax.bar([x + shift for x in seeds], [10 * row[arm] for row in rows], .36, color=color, label=name)
        ax.axhline(10 * mean(row[arm] for row in rows), color=color, lw=.8, ls="--")
    ax.set_xticks(seeds, [str(row["seed"]) for row in rows])
    ax.set_xlabel("Training seed")
    ax.set_ylabel("Warehouse return success (%)")
    ax.set_ylim(0, 100)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=2)
    export(fig, "warehouse-return")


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
    fig, (ax,) = axes(1.7)
    left = [0.0] * len(rows)
    parts = [("both", "Both succeeded", "0.75"), ("fast_only", "Training simulator only", FIRST),
             ("mujoco_only", "MuJoCo only", SECOND), ("neither", "Neither succeeded", "0.92")]
    for part, name, color in parts:
        shares = [100 * row[part] / row["pairs"] for row in rows]
        ax.barh(range(len(rows)), shares, .55, left=left, color=color, edgecolor="black", lw=.4, label=name)
        left = [a + b for a, b in zip(left, shares)]
    ax.set_yticks(range(len(rows)), ["Learned skills", "Primitives", "Reactive"])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of paired attempts (%)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=4, columnspacing=1)
    export(fig, "engine-agreement")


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

    fig, (ax,) = axes(2.2)
    counts = Counter(r["difference_pp"] for r in rows)
    ax.scatter(*zip(*((gap, i + 1) for gap, n in counts.items() for i in range(n))), s=16, color="0.45", lw=0)
    ax.errorbar(estimate, -1, xerr=[[estimate - low], [high - estimate]], fmt="D", color=FIRST, capsize=2)
    ax.axvline(0, color="0.4", lw=.7, zorder=0)
    ax.set_ylim(-2, max(counts.values()) + 1)
    ax.set_yticks(range(0, max(counts.values()) + 1, 2))
    ax.set_xlabel("Difference in success, learned skills minus primitives (percentage points)")
    ax.set_ylabel("Training pairs")
    export(fig, "matched-training")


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


def world_plot():
    """One example map of each training environment, drawn from the map generator at the start of an attempt."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch, Rectangle

    from embodied.worlds import HEIGHT, LIFETIME, WIDTH, build_world

    names = ("Warehouse", "Hospital", "Forest", "Ice", "Disaster area", "Low gravity")
    fig = Figure(figsize=(COLUMN, 3.05), layout="constrained")
    for ax, family, letter, name in zip(fig.subplots(2, 3).flat, LIFETIME, "abcdef", names):
        world = build_world(family, 7294)

        def box(corners, **style):
            x0, y0, x1, y1 = corners
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, **style))
        for surface in world.surfaces:
            box(surface.box, facecolor="0.88", lw=0)
        for wall in world.walls[0]:
            box(wall, facecolor="0.25", lw=0)
        for gate in world.gates:
            box(gate.box, facecolor="white", edgecolor="0.25", hatch="//////", lw=.6)
        for actor in world.actors:
            ax.add_patch(Circle(actor.center(0, world.start), actor.radius, facecolor=SECOND, lw=0))
        ax.plot(*world.start, "o", color=FIRST, ms=4)
        ax.plot(*world.goal, "*", color="black", ms=6)
        ax.set(xlim=(0, WIDTH), ylim=(0, HEIGHT), aspect="equal", xticks=[], yticks=[])
        ax.set_title(f"({letter}) {name}", pad=3)
        ax.spines[:].set_visible(True)
    fig.legend([Line2D([], [], color=FIRST, marker="o", ls=""), Line2D([], [], color="black", marker="*", ls="", ms=6),
                Patch(facecolor="0.25"), Line2D([], [], color=SECOND, marker="o", ls="", ms=5),
                Patch(facecolor="white", edgecolor="0.25", hatch="//////"), Patch(facecolor="0.88")],
               ["Start", "Goal", "Wall", "Moving obstacle", "Closing gate", "Changed ground"],
               loc="outside lower center", ncols=6, columnspacing=1.2, handletextpad=.4)
    export(fig, "environments")


def mechanism_plot(columns):
    arms = [("primitive", "Primitive only"), ("updates", "Discovery, updates restored"),
            ("reuse", "Discovery, search steps stored"), ("shadow", "Search only"), ("discovery", "Discovery")]
    table = []
    for arm, _ in arms:
        point, low, high = summary(columns[f"{arm}_success"])
        table.append({"arm": arm, "success": point, "low": low, "high": high, "updates": mean(columns[f"{arm}_updates"])})
    fig, (ax,) = axes(1.75)
    intervals(ax, [name for _, name in arms], [[(r["success"], r["low"], r["high"]) for r in table]], zero=False)
    ax.set_xticks(range(20, 46, 5))
    ax.set_xlabel("Success on return to the warehouse (%)")
    side = ax.twinx()
    side.set_ylim(ax.get_ylim())
    side.set_yticks(range(len(arms)), [f"{row['updates']:,.0f}" for row in table])
    side.tick_params(axis="y", length=0)
    side.set_ylabel("Mean gradient updates")
    export(fig, "mechanism")
    return table


def tuning_plot(columns):
    from matplotlib.ticker import NullLocator

    levels, table = (1, 2, 4, 8), []
    fig, panels = axes(2.2, 2, sharey=True)
    for ax, scale, title in zip(panels, (1, 3), ("(a) 10,800 steps", "(b) 32,400 steps")):
        for shift, arm, color, marker in ((.97, "primitive", FIRST, "o"), (1.03, "reuse", SECOND, "s")):
            values = [summary(columns[f"{arm}_{scale}x_{level}u"]) for level in levels]
            table += [{"steps": scale, "updates": level, "arm": arm, "success": v[0], "low": v[1], "high": v[2]}
                      for level, v in zip(levels, values)]
            ax.errorbar([level * shift for level in levels], [v[0] for v in values],
                        yerr=[[v[0] - v[1] for v in values], [v[2] - v[0] for v in values]],
                        color=color, marker=marker, capsize=2, elinewidth=.8, capthick=.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(levels, [str(level) for level in levels])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(0, 60)
        ax.grid(axis="y", color=GRID_LINE, lw=.4)
        ax.set_title(title)
        ax.set_xlabel("Gradient updates per five steps")
    panels[0].set_ylabel("Success on return (%)")
    key(fig, ("Primitive only", "Discovery"))
    export(fig, "tuning")
    return table


def by_budget(rows, names, height, limits):
    """Contrasts in rows, step budgets in panels. Each row holds one interval per series and budget."""
    fig, panels = axes(height, 2, sharey=True, sharex=True)
    for budget, (ax, title) in enumerate(zip(panels, ("(a) 10,800 steps", "(b) 32,400 steps"))):
        intervals(ax, [name for name, _ in rows], [[cells[series][budget] for _, cells in rows] for series in (0, 1)])
        ax.set_title(title)
        ax.set_xlim(*limits)
    fig.supxlabel("Difference in success (percentage points)", fontsize=8)
    key(fig, names)
    return fig


def transfer_plot(columns):
    table, rows = [], []
    for left, right, name in (("reuse", "primitive", "Discovery \u2212\nprimitive only"),
                              ("reuse", "unused", "Running \u2212\nnever running skills")):
        cells = [[], []]
        for scale in ("1x_2u", "3x_1u"):
            for index, engine in enumerate(("fast", "mujoco")):
                values = gap(columns, f"{engine}_{left}_{scale}_success", f"{engine}_{right}_{scale}_success")
                cells[index].append(values)
                table.append({"contrast": f"{left}-{right}", "steps": scale[0], "engine": engine,
                              "difference_pp": values[0], "low_pp": values[1], "high_pp": values[2]})
        rows.append((name, cells))
    export(by_budget(rows, ("Training simulator", "MuJoCo"), 1.75, (-11, 6)), "transfer")
    return table


def retest_plot(columns):
    table, rows = [], []
    for right, saved, name in (("primitive_{}", "Discovery vs primitive only", "Discovery \u2212\nprimitive only"),
                               ("reuse_{}_off", "Same policies, skills on vs off", "Skills on \u2212 off,\nsame policies")):
        cells = [[], []]
        for scale in ("1x_2u", "3x_1u"):
            for index, condition in enumerate(("original_mujoco", "corrected")):
                values = gap(columns, f"{condition}_reuse_{scale}", f"{condition}_{right.format(scale)}")
                cells[index].append(values)
                table.append({"contrast": saved, "steps": scale[0], "reading": condition,
                              "difference_pp": values[0], "low_pp": values[1], "high_pp": values[2]})
        rows.append((name, cells))
    export(by_budget(rows, ("Original reading", "Corrected reading"), 1.75, (-11, 6)), "retest")
    return table


def exact_gap(left, right):
    """The paired difference with its interval. NumPy's mean rounds ties as the reports do."""
    import numpy as np
    values = np.array(left) - np.array(right)
    return (float(values.mean()), *summary(list(values))[1:])


def diagnosis_plot(columns):
    conditions = [("original_fast", "original_fast", "Training simulator"),
                  ("quickened", "quickened", "Training simulator, faster robot"),
                  ("original_mujoco", "original_mujoco", "MuJoCo"),
                  ("slowed", "slowed", "MuJoCo, slower robot"),
                  ("front_mujoco", "original_mujoco", "MuJoCo, stop near obstacles"),
                  ("every_mujoco", "original_mujoco", "MuJoCo, stop after one command")]
    table, series = [], [[], []]
    for condition, base, _ in conditions:
        for index, scale in enumerate(("1x_2u", "3x_1u")):
            values = exact_gap(columns[f"{condition}:reuse_{scale}"], columns[f"{base}:reuse_{scale}_off"])
            series[index].append(values)
            table.append({"condition": condition, "steps": scale[0], "difference_pp": values[0],
                          "low_pp": values[1], "high_pp": values[2]})
    fig, (ax,) = axes(2.5)
    intervals(ax, [name for _, _, name in conditions], series)
    ax.set_xlabel("Difference in success, skills on \u2212 off (percentage points)")
    key(fig, ("10,800 steps", "32,400 steps"))
    export(fig, "diagnosis")
    return table


def repeat_plot(columns):
    table, rows = [], []
    for left, right, name in (("given", "reuse", "Given repeats \u2212\ndiscovery"),
                              ("given", "primitive", "Given repeats \u2212\nprimitive only"),
                              ("reuse", "primitive", "Discovery \u2212\nprimitive only")):
        cells = [[], []]
        for scale in ("1x_2u", "3x_1u"):
            for index, engine in enumerate(("fast", "mujoco")):
                values = exact_gap(columns[f"{engine}:{left}_{scale}"], columns[f"{engine}:{right}_{scale}"])
                cells[index].append(values)
                table.append({"contrast": f"{left}-{right}", "steps": scale[0], "engine": engine,
                              "difference_pp": values[0], "low_pp": values[1], "high_pp": values[2]})
        rows.append((name, cells))
    export(by_budget(rows, ("Training simulator", "MuJoCo"), 2.2, (-11, 14)), "repeat")
    return table


def main():
    import matplotlib
    matplotlib.rcParams.update(STYLE)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", action="store_true", help="Only rebuild the 46-pair matched training study.")
    parser.add_argument("--fairness", action="store_true", help="Only rebuild the environment, five-arm, tuning, transfer, retest, diagnosis and repeat figures.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.matched:
        data, estimate, low, high = matched_summary(RESULTS / "matched-training")
        save_table("matched-training.csv", data)
        matched_plot(data, estimate, low, high)
        print(f"46 matched training pairs. Difference {estimate:.2f} pp [{low:.2f}, {high:.2f}].")
        return
    if args.fairness:
        world_plot()
        save_table("mechanism.csv", mechanism_plot(seed_columns("mechanism")))
        save_table("tuning.csv", tuning_plot(seed_columns("tuning")))
        save_table("transfer.csv", transfer_plot(seed_columns("crosscheck")))
        save_table("retest.csv", retest_plot(seed_columns("retest")))
        save_table("diagnosis.csv", diagnosis_plot(seed_columns("diagnosis")))
        save_table("repeat.csv", repeat_plot(seed_columns("repeat")))
        print("Rebuilt the environment, five-arm, tuning, transfer, retest, diagnosis and repeat figures from per-seed tables.")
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
