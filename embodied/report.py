"""Summaries and figures for the continuous lifetime experiments."""

import csv
import json
from pathlib import Path
from statistics import mean

from .environment import ACTION_NAMES
from .worlds import FAMILIES, LIFETIME


def table_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report_lifetime(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("The experimental matrix is incomplete.")
    runs = [json.loads(path.read_text()) for path in sorted(directory.glob("*/summary.json"))]
    regimes = manifest["regimes"]
    rows, family_rows, proposals = [], [], []
    for run in runs:
        for stage in run["stages"]:
            rows.append({"regime": run["regime"], "seed": run["seed"], "family": stage["family"],
                         "stage": stage["stage"], "before_success": stage["pre"]["success"],
                         "mid_success": stage["milestones"][0]["success"], "after_success": stage["post"]["success"],
                         "warehouse_success": stage["warehouse"]["success"],
                         "before_goal_distance": stage["pre"]["goal_distance"],
                         "after_goal_distance": stage["post"]["goal_distance"],
                         "masked_success": stage["primitive_only_evaluation"]["success"],
                         "option_calls": stage["post"]["option_calls"], "options_saved": stage["skill_library_size"],
                         "temporarily_blocked": len(stage["blocked"]),
                         "prior_error": stage["mobility"]["prior_error"], "updated_error": stage["mobility"]["updated_error"]})
            for candidate in stage["skill_proposals"]:
                item = candidate.get("candidate", {})
                validation = candidate.get("validation") or {}
                proposals.append({"regime": run["regime"], "seed": run["seed"], "family": stage["family"],
                                  "episode": candidate["episode"], "accepted": candidate["accepted"],
                                  "primitives": " / ".join(ACTION_NAMES[i] for i in item.get("actions", [])),
                                  "source_world": item.get("source"), "generator": item.get("creation"),
                                  "validation_delta": validation.get("difference"),
                                  "validation_trials": validation.get("trials"), "reason": candidate.get("reason")})
        for family, trial in run["final_family_checks"].items():
            family_rows.append({"regime": run["regime"], "seed": run["seed"], "family": family, **trial})
    table_rows(directory / "checkpoints.csv", rows)
    table_rows(directory / "family-evaluations.csv", family_rows)
    if proposals:
        table_rows(directory / "skill-proposals.csv", proposals)

    counts = sum(run["training_episodes"] for run in runs)
    lines = ["# Continuous robot lifelong-learning benchmark", "",
             f"**{len(runs)} runs** · **{manifest['seeds']} independent seeds per regime** · "
             f"**{counts:,} training navigation episodes**", "",
             "The curriculum goes from warehouse through hospital, forest, ice and disaster to unknown planet. "
             "The warehouse return evaluates the original frozen worlds after unknown-planet training. The agents "
             "receive no additional warehouse updates for that evaluation.", "",
             "| Regime | First warehouse | Warehouse return | Unknown planet before training | Unknown planet after training | "
             "Nine other families at final test |",
             "|---|---:|---:|---:|---:|---:|"]
    paired = {}
    for regime in regimes:
        samples = [run for run in runs if run["regime"] == regime]
        points = lambda data: f"{mean(data):.1%}"
        paired[regime] = {run["seed"]: run["warehouse_return"]["success"] for run in samples}
        lines.append(f'| {regime} | {points(run["warehouse_first"]["success"] for run in samples)} '
                     f'| {points(run["warehouse_return"]["success"] for run in samples)} '
                     f'| {points(run["unknown_before_training"]["success"] for run in samples)} '
                     f'| {points(run["stages"][-1]["post"]["success"] for run in samples)} '
                     f'| {points(test["success"] for run in samples for test in run["final_family_checks"].values() if test["outside_curriculum"])} |')
    if "lifelong" in paired:
        differences = []
        for arm in ("reset", "primitive"):
            if arm in paired:
                matched = sorted(paired["lifelong"].keys() & paired[arm].keys())
                values = [paired["lifelong"][seed] - paired[arm][seed] for seed in matched]
                differences.append(f'lifelong minus {arm} {100 * mean(values):+.1f} points '
                                   f'(per-seed range {100 * min(values):+.1f} to {100 * max(values):+.1f})')
        if differences:
            lines.extend(["", "Warehouse return seed-paired differences · " + " · ".join(differences) + "."])
    lines.extend(["", "## Discovered options and prior correction", "",
                  "| Regime | Programs admitted | Programs with distinct primitives | Post-stage calls per episode | "
                  "Warehouse-return calls per episode | Harmful option flags | Prior error before → after |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for regime in regimes:
        active = [item for item in proposals if item["regime"] == regime and item["accepted"]]
        varied = sum(len(set(item["primitives"].split(" / "))) > 1 for item in active)
        stages = [row for row in rows if row["regime"] == regime]
        returns = [run["warehouse_return"]["option_calls"] for run in runs if run["regime"] == regime]
        lines.append(f'| {regime} | {len(active)} | {varied} | {mean(row["option_calls"] for row in stages):.2f} '
                     f'| {mean(returns):.2f} | {sum(row["temporarily_blocked"] for row in stages)} '
                     f'| {mean(row["prior_error"] for row in stages):.2f} → {mean(row["updated_error"] for row in stages):.2f} |')
    lines.extend(["", "Programs come from executed action segments or their mutated recombinations. Admission compares "
                  "the candidate with the primitive policy on independent held-out initiation states. "
                  "The proposed program, paired reward change and validation count are in the proposal log. "
                  "Post-stage calls measure actual deployment and can be sparse even when a candidate is admitted.",
                  "", "The warehouse return comparison includes all shared representations and replay experience. "
                  "The primitive-only continual control isolates the contribution of admitting options. "
                  "With a small seed count, results are descriptive.",
                  "", "[Per-stage metrics](checkpoints.csv) · [Background families](family-evaluations.csv) "
                  "· [Learning plot](lifetime-curves.png)"])
    if proposals:
        lines.append("[Skill proposal and admission log](skill-proposals.csv)")
    (directory / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(directory, regimes, rows, family_rows)
    print(f"Report written to {directory / 'REPORT.md'}")


def plot(directory, regimes, rows, family_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.1, 4.4), layout="constrained",
                             gridspec_kw={"width_ratios": [1.12, 1]})
    colors = ("#195bc7", "#ba5730", "#20896a", "#764cb0")
    for regime, color in zip(regimes, colors):
        values = [mean(row["warehouse_success"] for row in rows if row["regime"] == regime and row["stage"] == stage)
                  for stage in range(len(LIFETIME))]
        axes[0].plot(range(len(LIFETIME)), values, "o-", color=color, label=regime, linewidth=2.1)
    axes[0].set_title("Return to the same warehouse maps", loc="left", weight="bold")
    axes[0].set_ylabel("Success rate")
    axes[0].set_xticks(range(len(LIFETIME)), [name.replace("_", " ") for name in LIFETIME], rotation=24)
    axes[0].set_ylim(-.02, 1.02)
    axes[0].set_xlabel("Most recent training environment")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=.22)
    matrix = [[mean(row["success"] for row in family_rows if row["family"] == family and row["regime"] == regime)
               for regime in regimes] for family in FAMILIES]
    image = axes[1].imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    axes[1].set_xticks(range(len(regimes)), regimes, rotation=18)
    axes[1].set_yticks(range(len(FAMILIES)), [family.replace("_", " ") for family in FAMILIES], fontsize=8)
    axes[1].set_title("Final evaluation across 15 families", loc="left", weight="bold")
    for y, group in enumerate(matrix):
        for x, value in enumerate(group):
            axes[1].text(x, y, f"{value:.0%}", ha="center", va="center", color="white" if value > .57 else "#18324a",
                         fontsize=7)
    fig.colorbar(image, ax=axes[1], fraction=.04, label="Success rate")
    fig.savefig(directory / "lifetime-curves.png", dpi=165)
    plt.close(fig)
