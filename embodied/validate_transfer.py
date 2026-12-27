"""Cross-engine comparison with matched worlds and fixed controller provenance.

Run from the project root with python -m embodied.validate_transfer OUTPUT.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

FAMILIES = ("warehouse", "forest", "ice", "disaster", "unknown_planet")
SEEDS = range(20, 25)
REGIMES = ("lifelong", "primitive")
ENGINES = ("fast", "mujoco")
POLICIES = ["reactive"] + [f"{regime}_s{seed}" for regime in REGIMES for seed in SEEDS]
WORLDS = [(name, 91_300_000 + 100 * i + j)
          for i, name in enumerate(FAMILIES) for j in range(5)]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_rows(rows):
    expected = {(policy, family, seed, engine) for policy in POLICIES
                for family, seed in WORLDS for engine in ENGINES}
    observed = {(r["policy"], r["family"], r["scenario_seed"], r["engine"]) for r in rows}
    if observed != expected or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicate controller/world/engine observations.")
    for row in rows:
        regime, _, seed = row["policy"].partition("_s")
        if (regime, int(seed) if seed else None) != (row["regime"], row["training_seed"]):
            raise ValueError("Controller metadata disagrees with the policy identifier.")
    if any(r["option_calls"] for r in rows if r["regime"] != "lifelong"):
        raise ValueError("A baseline invoked a discovered option.")


def run(output, campaign):
    import mujoco
    import torch
    from .environment import NavigationEnv, MAX_STEPS
    from .learning import Learner
    from .physics import PhysicsEnv, rollout

    torch.set_num_threads(1)
    policies = {"reactive": None}
    provenance = {"reactive": {"controller": "embodied.physics.reactive", "regime": "reactive",
                               "training_seed": None}}
    for label in POLICIES[1:]:
        source = campaign / label / "final.pt"
        policy = Learner.load(source)
        policy.net.eval()
        policies[label] = policy
        regime, seed = label.rsplit("_s", 1)
        provenance[label] = {"regime": regime, "training_seed": int(seed),
                             "checkpoint": f"{label}/final.pt", "sha256": sha256(source.read_bytes()).hexdigest(),
                             "skills": len(policy.skills), "blocked": sorted(policy.blocked)}

    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "question": "How often do success outcomes change across physics engines for fixed policies?",
        "primary": "Paired fraction of binary success disagreements by regime over the same controller and world.",
        "secondary": "Success, contacts per episode and option use. MuJoCo lifelong minus primitive success "
                     "paired by training seed over the same 25 worlds. All analyses descriptive.",
        "world_design": "91,300,000 + family index * 100 + index 0 through 4. No exclusion or early stopping.",
        "families": FAMILIES, "worlds": WORLDS, "engines": ENGINES, "policy_source": campaign.name,
        "controllers": provenance, "max_steps": MAX_STEPS, "mobility_hint": 0.75,
        "evaluation": "Frozen, greedy, closed-loop, identical default mobility hint. Shared ranging interface. "
                      "Contact denotes a control interval with a detected obstacle contact in the respective model.",
        "sample_replays": "First warehouse seed, MuJoCo, reactive and both learned regimes at training seed 20.",
        "torch_version": torch.__version__, "mujoco_version": mujoco.__version__
    }
    write_json(output / "protocol.json", protocol)
    records = []
    with torch.inference_mode():
        for family, seed in WORLDS:
            for label, policy in policies.items():
                source = provenance[label]
                for engine, cls in zip(ENGINES, (NavigationEnv, PhysicsEnv)):
                    env = cls(family)
                    env.validation_seed = seed
                    result, trace = rollout(env, policy)
                    if env.mobility_hint != protocol["mobility_hint"]:
                        raise ValueError("Mobility hint differs from protocol.")
                    identity = {"family": family, "scenario_seed": seed, "policy": label, "engine": engine,
                                "regime": source["regime"], "training_seed": source["training_seed"]}
                    records.append({**identity, **result, "terminated": env.terminated, "truncated": env.truncated})
                    if engine == "mujoco" and seed == WORLDS[0][1] and source["training_seed"] in (None, 20):
                        write_json(output / f"{label}-warehouse.json", {**identity, "frames": trace})
                    env.close()
            print(f"{len(records)} episodes completed", flush=True)
    check_rows(records)
    write_json(output / "results.json", {"mujoco_version": mujoco.__version__, "episodes": records})
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize(rows):
    """Pair on the full scenario and controller, independent of record order."""
    paired = {engine: {(r["policy"], r["family"], r["scenario_seed"]): r
                       for r in rows if r["engine"] == engine} for engine in ENGINES}
    fast, physical = paired["fast"], paired["mujoco"]
    if not fast or fast.keys() != physical.keys() or len(rows) != len(fast) * 2:
        raise ValueError("Misaligned engine samples.")
    lost = sum(fast[k]["success"] and not physical[k]["success"] for k in fast)
    gained = sum(physical[k]["success"] and not fast[k]["success"] for k in fast)
    metrics = {"pairs": len(fast), "fast_only": lost, "mujoco_only": gained,
               "disagreement": (lost + gained) / len(fast)}
    for name, episodes in paired.items():
        for field in ("success", "contacts", "option_calls"):
            metrics[f"{name}_{field}"] = mean(r[field] for r in episodes.values())
    return metrics


def report(output):
    rows = json.loads((output / "results.json").read_text(encoding="utf-8"))["episodes"]
    check_rows(rows)
    summaries = {regime: summarize([r for r in rows if r["regime"] == regime])
                 for regime in (*REGIMES, "reactive")}
    scores = {label: summarize([r for r in rows if r["policy"] == label]) for label in POLICIES}
    diffs = [scores[f"lifelong_s{s}"]["mujoco_success"] - scores[f"primitive_s{s}"]["mujoco_success"]
             for s in SEEDS]
    write_json(output / "summary.json", {"regimes": summaries, "policies": scores,
                                         "paired_mujoco_differences": dict(zip(SEEDS, diffs))})
    lines = [
        "# Do the same controllers succeed on the same maps in both simulators?", "",
        "We froze ten final checkpoints from the [continuous replication](../embodied-replication/REPORT.md) "
        "and added the hand-coded reactive controller. Each ran on the same 25 new worlds in both engines "
        "(550 closed-loop episodes). Each family contributed five worlds. The [protocol](protocol.json), "
        "including the seed list and checkpoint checksums, was written before evaluation.", "",
        "## Success by engine", "",
        "Each pair uses the same controller and scenario. Disagreement counts pairs where only one engine "
        "reached the goal, even when gains and losses cancel in the average.", "",
        "| Controller | Pairs | Fast | MuJoCo | Fast only | MuJoCo only | Disagreement |",
        "|---|---:|---:|---:|---:|---:|---:|"
    ]
    names = {"lifelong": "Continual with options", "primitive": "Continual without options",
             "reactive": "Reactive"}
    for label, m in summaries.items():
        lines.append(f'| {names[label]} | {m["pairs"]} | {m["fast_success"]:.1%} | '
                     f'{m["mujoco_success"]:.1%} | {m["fast_only"]} | {m["mujoco_only"]} | '
                     f'{m["disagreement"]:.1%} |')
    lines += ["", "## MuJoCo by paired training seed", "",
              "| Training seed | With options | Without options | Difference (percentage points) |",
              "|---|---:|---:|---:|"]
    for seed, diff in zip(SEEDS, diffs):
        lines.append(f'| {seed} | {scores[f"lifelong_s{seed}"]["mujoco_success"]:.0%} | '
                     f'{scores[f"primitive_s{seed}"]["mujoco_success"]:.0%} | {diff*100:+.1f} |')
    lines += ["", f"Mean difference was {mean(diffs)*100:+.1f} percentage points across five training "
              f"seed pairs, ranging from {min(diffs)*100:+.1f} to {max(diffs)*100:+.1f}. "
              "Both learning and action availability differ between these regimes. This comparison cannot "
              "isolate the effect of invoking a learned option.", "",
              "## Contacts and option use", "",
              "| Controller | Fast contacts | MuJoCo contacts | Fast calls | MuJoCo calls |",
              "|---|---:|---:|---:|---:|"]
    for label, m in summaries.items():
        lines.append(f'| {names[label]} | {m["fast_contacts"]:.2f} | {m["mujoco_contacts"]:.2f} | '
                     f'{m["fast_option_calls"]:.2f} | {m["mujoco_option_calls"]:.2f} |')
    lines += ["", "Counts are means per episode. Each engine counts control intervals with detected "
              "obstacle contact under its own dynamics. The engines share a ranging interface and the "
              "same default mobility estimate (0.75), independent of remembered calibration.", "",
              "These are descriptive simulation results on 25 shared maps. The 125 pairs per learned "
              "regime reuse five policies, and the reactive baseline has one controller. This test adds "
              "fresh worlds without adding independent training seeds or hardware evidence.", "",
              "## Reproduction", "",
              "Run `python -m embodied.validate_transfer results/new-transfer` from the project root "
              "with the replication checkpoints present. To regenerate only the tables, run "
              "`python -m embodied.validate_transfer results/transfer-validation --report-only`.", "",
              "[Episode data](episodes.csv) · [Paired summaries](summary.json) · "
              "[MuJoCo warehouse traces for the reactive controller](reactive-warehouse.json), "
              "[lifelong_s20](lifelong_s20-warehouse.json) and [primitive_s20](primitive_s20-warehouse.json)."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--campaign", type=Path, default=Path("results/embodied-replication"))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        run(args.output, args.campaign)
    report(args.output)


if __name__ == "__main__":
    main()
