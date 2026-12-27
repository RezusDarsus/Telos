"""Build a reproducible statistical report from raw benchmark outputs."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean

from .experiment import GENERATIONS


SPLITS = ("retention", "shift", "unseen")
COMPARED = ("A", "B", "C", "D-local", "D", "E", "E-live", "E-random", "E-static",
            "E-fixed", "E-reset", "E-single", "E-no-evolution",
            "Library-static-fixed", "Library-static-updated", "Library-adaptive-fixed", "Library-adaptive-updated")
METRICS = ("success", "steps", "energy", "collisions", "shield", "near_hazard", "safety_stops",
           "operator_actions", "skill_calls", "goal_distance")


def read_runs(directory: Path) -> list[dict]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Report requires a completed benchmark matrix")
    runs = []
    for name in manifest["planned_runs"]:
        path = directory / name
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        with (path / "episodes.jsonl").open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        groups = defaultdict(list)
        for row in rows:
            if row["split"] in SPLITS:
                groups[row["generation"], row["split"], "all"].append(row)
                groups[row["generation"], row["split"], row["scenario"]["context"]].append(row)
        summary["groups"] = groups
        runs.append(summary)
    return runs


def interval(values: list[float]) -> tuple[float, float, float]:
    estimate = mean(values)
    if len(values) < 2:
        return estimate, estimate, estimate
    rng = Random(90210)
    samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2500))
    return estimate, samples[62], samples[2437]


def row_metrics(rows: list[dict]) -> dict:
    successful = [row for row in rows if row["success"]]
    return {**{key: mean(row[key] for row in rows) for key in METRICS},
            "successful_energy": (mean(row["energy"] for row in successful) if successful else None),
            "successful_steps": (mean(row["steps"] for row in successful) if successful else None),
            "distinct_skills": len({skill for row in rows for skill in row["skills_used"]}),
            "evaluated_worlds": len(rows)}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percentage(value: float) -> str:
    return f"{value:.1%}"


def comparison_rows(runs: list[dict]) -> list[dict]:
    index = {(run["arm"], run["prior"], run["seed"]): run for run in runs}
    contrasts = (
        ("E", "A"), ("C", "A"), ("E", "B"), ("E", "C"), ("E", "D-local"),
        ("E", "E-random"), ("E", "E-static"), ("E", "E-fixed"), ("E", "E-reset"),
        ("E", "E-single"), ("E", "E-no-evolution"), ("D", "D-local"), ("E-live", "E"),
        ("Library-static-updated", "Library-static-fixed"),
        ("Library-adaptive-updated", "Library-adaptive-fixed"),
        ("Library-adaptive-fixed", "Library-static-fixed"),
        ("Library-adaptive-updated", "Library-static-updated"),
    )
    rows = []
    for left, right in contrasts:
        for prior in sorted({run["prior"] for run in runs if run["arm"] == left}):
            left_runs = [run for run in runs if run["arm"] == left and run["prior"] == prior]
            right_prior = "none" if right in ("A", "C") else prior
            right_runs = [index.get((right, right_prior, run["seed"])) for run in left_runs]
            pairs = [(a, b) for a, b in zip(left_runs, right_runs) if b is not None]
            if not pairs:
                continue
            for split in SPLITS:
                def outcome(run, generation):
                    return mean(row["success"] for row in run["groups"][generation, split, "all"])

                measures = {
                    "final_success": [outcome(a, GENERATIONS) - outcome(b, GENERATIONS) for a, b in pairs],
                    "mean_checkpoint_success": [
                        mean(outcome(a, g) - outcome(b, g) for g in range(1, GENERATIONS + 1)) for a, b in pairs],
                }
                if split == "retention":
                    measures["retention_change_g3_to_g6"] = [
                        (outcome(a, 6) - outcome(a, 3)) - (outcome(b, 6) - outcome(b, 3)) for a, b in pairs]
                for metric, differences in measures.items():
                    estimate, low, high = interval(differences)
                    rows.append({"arm": left, "reference": right, "prior": prior, "split": split,
                                 "metric": metric, "paired_seeds": len(differences),
                                 "difference": estimate, "ci95_low": low, "ci95_high": high})
    return rows


def library_factorial(by_run: list[dict]) -> list[dict]:
    """Estimate paired factor effects on the frozen generation-6 unseen worlds."""
    arms = ("Library-static-fixed", "Library-static-updated",
            "Library-adaptive-fixed", "Library-adaptive-updated")
    index = {(row["arm"], row["prior"], row["context"], row["seed"]): row
             for row in by_run if row["arm"] in arms and row["generation"] == GENERATIONS
             and row["split"] == "unseen"}
    pairs = sorted({(prior, context) for _, prior, context, _ in index})
    results = []
    for prior, context in pairs:
        seeds = sorted({seed for arm, level, setting, seed in index
                        if arm == arms[0] and level == prior and setting == context
                        and all((candidate, prior, context, seed) in index for candidate in arms)})
        if not seeds:
            continue
        for metric in ("success", "energy", "steps", "near_hazard"):
            differences = defaultdict(list)
            for seed in seeds:
                static_fixed, static_updated, adaptive_fixed, adaptive_updated = (
                    index[arm, prior, context, seed][metric] for arm in arms
                )
                correction_static = static_updated - static_fixed
                correction_adaptive = adaptive_updated - adaptive_fixed
                differences["belief_update"].append((correction_static + correction_adaptive) / 2)
                differences["adaptive_priority"].append(
                    ((adaptive_fixed - static_fixed) + (adaptive_updated - static_updated)) / 2)
                differences["interaction"].append(correction_adaptive - correction_static)
            for effect, values in differences.items():
                estimate, low, high = interval(values)
                results.append({"prior": prior, "context": context, "metric": metric, "effect": effect,
                                "paired_seeds": len(seeds), "difference": estimate,
                                "ci95_low": low, "ci95_high": high})
    return results


def figures(directory: Path, runs: list[dict], reference_prior: str, highlights: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.24,
                         "figure.facecolor": "#fcfcfa", "axes.facecolor": "#fcfcfa"})

    def curves(ax, getter, arms, ylabel):
        for arm in arms:
            prior = "none" if arm in ("A", "C") else reference_prior
            cohort = [row for row in runs if row["arm"] == arm and row["prior"] == prior]
            if not cohort:
                continue
            points = [interval([getter(run, g) for run in cohort]) for g in range(1, 7)]
            x = [cohort[0]["checkpoints"][g - 1]["twin_episodes"] for g in range(1, 7)]
            line, = ax.plot(x, [point[0] for point in points], marker="o", markersize=4, label=arm.removeprefix("Library-"))
            ax.fill_between(x, [point[1] for point in points], [point[2] for point in points],
                            alpha=0.1, color=line.get_color(), linewidth=0)
        ax.set_ylim(-0.025, 1.025)
        ax.set_xlabel("Cumulative twin training episodes")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=9)

    def success(run, generation):
        return mean(row["success"] for row in run["groups"][generation, "unseen", "all"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.25), layout="constrained")
    curves(axes[0], success, highlights, "Unseen task success rate")
    axes[0].set_title("Generalization during training", loc="left", weight="bold")
    correction_arms = [arm for arm in ("B", "E", "E-random", "E-fixed", "E-live",
                                       "Library-static-fixed", "Library-static-updated")
                       if arm in highlights]
    if correction_arms:
        curves(axes[1], lambda run, g: run["checkpoints"][g - 1]["belief_accuracy"],
               correction_arms, "Terrain belief accuracy")
    else:
        axes[1].axis("off")
    axes[1].set_title("Prior knowledge correction", loc="left", weight="bold")
    fig.suptitle(f"Navigation benchmark | {reference_prior}% incorrect terrain priors in prior-enabled arms"
                 if reference_prior != "none" else "Navigation benchmark | No supplied terrain priors",
                 weight="bold")
    for ax in axes:
        ax.set_xticks([runs[0]["checkpoints"][g - 1]["twin_episodes"] for g in range(1, 7)])
    fig.savefig(directory / "learning-curves.png", dpi=170)
    plt.close(fig)

    selected = next((run for run in runs if run["arm"] == "E" and run["prior"] == reference_prior), runs[0])
    run_dir = directory / "runs" / f"{selected['arm']}_p{selected['prior']}_s{selected['seed']:03d}"
    demo = json.loads((run_dir / "demo.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6.3, 6.3), layout="constrained")
    size = demo["scenario"]["size"]
    ax.set(xlim=(-0.5, size - 0.5), ylim=(size - 0.5, -0.5), aspect="equal",
           xticks=range(size), yticks=range(size))
    if demo["walls"]:
        ax.scatter(*zip(*demo["walls"]), marker="s", s=410, color="#353d47", label="Wall")
    for index, track in enumerate(demo["tracks"]):
        ax.plot(*zip(*track), "--", color="#e07a28", linewidth=2,
                alpha=0.7, label="Moving obstacle track" if index == 0 else None)
    points = [demo["start"]] + [point[:2] for point in demo["trace"]]
    ax.plot(*zip(*points), color="#155fa0", linewidth=2.5, marker=".", label="Robot path")
    ax.scatter(*demo["start"], color="#14887a", s=100, zorder=5, label="Start")
    ax.scatter(*demo["goal"], color="#b32554", marker="*", s=210, zorder=5, label="Goal")
    outcome = "goal reached" if demo["success"] else "goal missed"
    ax.set_title(f"Selected unseen episode | {outcome}", loc="left", weight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncols=3, frameon=False, fontsize=8)
    fig.savefig(directory / "navigation-example.png", dpi=160)
    plt.close(fig)


def render(directory: Path) -> None:
    runs = read_runs(directory)
    by_run = []
    for run in runs:
        for (generation, split, context), rows in sorted(run["groups"].items()):
            checkpoint = run["checkpoints"][generation - 1]
            by_run.append({"arm": run["arm"], "prior": run["prior"], "seed": run["seed"],
                           "split": split, "context": context, **checkpoint, **row_metrics(rows)})
    write_csv(directory / "metrics.csv", by_run)
    comparisons = comparison_rows(runs)
    if comparisons:
        write_csv(directory / "paired-comparisons.csv", comparisons)

    factorial = library_factorial(by_run)
    if factorial:
        write_csv(directory / "factorial-effects.csv", factorial)

    final = [row for row in by_run if row["generation"] == GENERATIONS
             and row["split"] == "unseen" and row["context"] == "all"]
    headers = [
        "# Navigation benchmark results", "",
        f"Completed runs **{len(runs)}**. Training twin episodes **{sum(r['train_episodes'] for r in runs):,}**. "
        f"Training primitive steps **{sum(r['train_steps'] for r in runs):,}**.", "",
        "Unseen-world metrics after generation 6. Success and its 95% percentile bootstrap interval "
        "use the independent training seed as the resampling unit. Energy, steps, shield interventions "
        "and near-hazard counts are per episode across both successful and unsuccessful episodes.", "",
        "| Arm | Incorrect priors | Seeds | Success (95% interval) | Energy | Steps | Collisions "
        "| Shield interventions | Near hazard | Belief accuracy | Distinct skills |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in COMPARED:
        for prior in ("none", "0", "30", "50", "70", "100"):
            cohort = [row for row in final if row["arm"] == arm and row["prior"] == prior]
            if not cohort:
                continue
            success, low, high = interval([row["success"] for row in cohort])
            averages = {metric: mean(row[metric] for row in cohort) for metric in (
                "energy", "steps", "collisions", "shield", "near_hazard", "belief_accuracy", "distinct_skills")}
            cells = [arm, prior if prior == "none" else f"{prior}%", str(len(cohort)),
                     f"{percentage(success)} ({percentage(low)} to {percentage(high)})",
                     *[f"{averages[key]:.2f}" for key in ("energy", "steps", "collisions", "shield", "near_hazard")],
                     percentage(averages["belief_accuracy"]), f"{averages['distinct_skills']:.2f}"]
            headers.append("| " + " | ".join(cells) + " |")
    headers.extend(["", "Each seed uses the same frozen evaluation maps across arms and checkpoints. "
                    "Intervals are descriptive and unadjusted for multiple comparisons. Comparisons use matched seeds.",
                    "", "See [seed-level metrics](metrics.csv) and the raw records in the run directories."])
    if comparisons:
        headers.append("See [paired comparisons](paired-comparisons.csv) for seed-paired differences.")
    if factorial:
        headers.extend(["", "## Matched effects at 50% prior corruption", "",
                        "Final unseen success. Effects and intervals are in percentage points. "
                        "Each main effect averages over both levels of the other factor. "
                        "The interaction is the correction effect under adaptive weights minus "
                        "the correction effect under static weights.", "",
                        "| Effect | Difference | 95% interval | Paired seeds |",
                        "|---|---:|---:|---:|"])
        labels = {"belief_update": "Update beliefs from probes", "adaptive_priority": "Adapt priorities",
                  "interaction": "Belief update × adaptive priorities"}
        primary = [row for row in factorial if row["prior"] == "50" and row["context"] == "all"
                   and row["metric"] == "success"]
        for row in primary:
            headers.append(f'| {labels[row["effect"]]} | {100 * row["difference"]:+.1f} '
                           f'| {100 * row["ci95_low"]:+.1f} to {100 * row["ci95_high"]:+.1f} '
                           f'| {row["paired_seeds"]} |')
        headers.extend(["", "[Factor effects by corruption level and task context](factorial-effects.csv)"])
    headers.extend(["", "[Learning curves](learning-curves.png) · [Example trajectory](navigation-example.png)"])
    (directory / "REPORT.md").write_text("\n".join(headers) + "\n", encoding="utf-8")
    reference_prior = "50" if any(row["prior"] == "50" for row in final) else final[-1]["prior"]
    highlights = [arm for arm in COMPARED if any(row["arm"] == arm for row in final)]
    figures(directory, runs, reference_prior, highlights)
    print(f"Report written to {directory / 'REPORT.md'}")
