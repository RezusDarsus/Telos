"""Independent seed splits and lifelong robot evaluation."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from .environment import assay_mobility
from .learning import Learner
from .worlds import FAMILIES, LIFETIME

REGIMES = ("lifelong", "reset", "primitive", "frozen-prior")
SPLITS = {"train": 10_000, "select": 20_000, "validate": 30_000, "guard": 40_000, "assay": 50_000,
          "assay-reference": 60_000, "test": 70_000, "family-test": 80_000}
WRONG_PRIORS = {"warehouse": 0.62, "hospital": 0.72, "forest": 2.08, "ice": 2.23,
                "disaster": 0.52, "unknown_planet": 2.18}
MEASURES = ("success", "reward", "steps", "contacts", "energy", "charge",
            "option_calls", "goal_distance", "charge_steps")


def seeds_for(seed, family, role, count, stage=0):
    base = (seed * len(FAMILIES) + FAMILIES.index(family) + 1) * 100_000
    offset = SPLITS[role]
    if role not in ("test", "family-test"):
        offset += 500 * stage
    return range(base + offset, base + offset + count)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def metrics(rows):
    return {key: mean(row[key] for row in rows) for key in MEASURES} | {
        "episodes": len(rows), "distinct_options": len({index for row in rows for index in row["options_used"]})
    }


def evaluate(agent, family, seeds, mobility, *, primitive_only=False):
    return [agent.episode(family, seed, mobility, primitives_only=primitive_only) | {"scenario_seed": seed}
            for seed in seeds]


def run_lifetime(regime, seed, training, testing, output: Path):
    torch.set_num_threads(1)
    start_time = perf_counter()
    agent = Learner(seed + 281)
    memory, stages, raw, tests, replays = {}, [], [], {}, []
    output.mkdir(parents=True)
    best_warehouse = best_unknown = None
    for stage, family in enumerate(LIFETIME):
        if stage and regime == "reset":
            agent = Learner(seed + 281)
            memory.clear()
        initial = memory.get(family, WRONG_PRIORS[family])
        test = seeds_for(seed, family, "test", testing)
        agent.blocked.clear()
        pre = evaluate(agent, family, test, initial)
        assay, values = assay_mobility(family, seeds_for(seed, family, "assay", 1, stage).start)
        reference, reference_values = assay_mobility(
            family, seeds_for(seed, family, "assay-reference", 1, stage).start)
        revised = initial if regime == "frozen-prior" else assay
        memory[family] = revised
        guard = (agent.check_transfer(family, seeds_for(seed, family, "guard", 4, stage), revised)
                 if regime != "primitive" else [])
        milestones, discovery = [], []
        for index, scenario_seed in enumerate(seeds_for(seed, family, "train", training, stage)):
            row = agent.episode(family, scenario_seed, revised, learn=True, primitives_only=regime == "primitive",
                                epsilon=max(0.12, 0.55 - 0.40 * index / max(1, training - 1)))
            raw.append({key: value for key, value in row.items() if key != "frames"} |
                       {"stage": stage, "family": family, "scenario_seed": scenario_seed})
            if (index + 1) in (training // 2, training):
                if regime != "primitive":
                    proposal = agent.discover(family, seeds_for(seed, family, "select", 3, 2 * stage + len(milestones)),
                                              seeds_for(seed, family, "validate", 4, 2 * stage + len(milestones)), revised)
                    discovery.append(proposal | {"episode": index + 1})
                checkpoint = evaluate(agent, family, test, revised)
                milestones.append({"training_episodes": index + 1, **metrics(checkpoint)})
        post = evaluate(agent, family, test, revised)
        masked = evaluate(agent, family, test, revised, primitive_only=True) if agent.skills else post
        warehouse_tests = seeds_for(seed, "warehouse", "test", testing)
        warehouse = (post if family == "warehouse" else evaluate(
            agent, "warehouse", warehouse_tests, memory.get("warehouse", WRONG_PRIORS["warehouse"])))
        if family in ("warehouse", "unknown_planet"):
            chosen = max(post, key=lambda row: (row["success"], row["option_calls"] > 0, row["reward"]))
            replay = agent.episode(family, chosen["scenario_seed"], revised, capture=True)
            replays.append({"family": family, "stage": stage, "scenario_seed": chosen["scenario_seed"],
                            "checkpoint": "first warehouse" if stage == 0 else "after unknown planet",
                            "skills": [list(skill.actions) for skill in agent.skills], **replay})
        stages.append({"stage": stage, "family": family, "pre": metrics(pre), "post": metrics(post),
                       "primitive_only_evaluation": metrics(masked), "warehouse": metrics(warehouse),
                       "milestones": milestones, "skill_library_size": len(agent.skills),
                       "blocked": sorted(agent.blocked), "transfer_probe": guard, "skill_proposals": discovery,
                       "mobility": {"before": initial, "after": revised, "measured": values,
                                    "independent_reference": reference, "reference_measurements": reference_values,
                                    "prior_error": abs(initial - reference), "updated_error": abs(revised - reference)}})
        tests[str(stage)] = {"pre": pre, "post": post, "masked": masked, "warehouse": warehouse}
        if family == "warehouse":
            agent.save(output / "warehouse.pt")
            best_warehouse = warehouse
        if family == "unknown_planet":
            best_unknown = pre

    final = {}
    unknown_families = set(FAMILIES) - set(LIFETIME)
    for family in FAMILIES:
        hint = memory.get(family, WRONG_PRIORS.get(family, 0.75))
        final[family] = metrics(evaluate(agent, family, seeds_for(seed, family, "family-test", testing), hint))
        final[family]["outside_curriculum"] = family in unknown_families

    return_warehouse = tests[str(len(LIFETIME)-1)]["warehouse"]
    choice = max(return_warehouse, key=lambda row: (row["success"], row["reward"]))["scenario_seed"]
    replay = agent.episode("warehouse", choice, memory.get("warehouse", WRONG_PRIORS["warehouse"]), capture=True)
    replays.append({"family": "warehouse", "stage": len(LIFETIME), "checkpoint": "warehouse return",
                    "scenario_seed": choice, "skills": [list(skill.actions) for skill in agent.skills], **replay})
    agent.save(output / "final.pt")
    save(output / "replays.json", replays)
    save(output / "evaluation.json", tests)
    with (output / "training.jsonl").open("w", encoding="utf-8") as records:
        for row in raw:
            records.write(json.dumps(row) + "\n")
    summary = {"regime": regime, "seed": seed, "training_per_stage": training,
               "testing_per_split": testing, "stages": stages, "final_family_checks": final,
               "unknown_before_training": metrics(best_unknown), "warehouse_first": metrics(best_warehouse),
               "warehouse_return": metrics(return_warehouse), "hint_memory": memory,
               "training_episodes": len(raw), "training_steps": sum(row["steps"] for row in raw),
               "seconds": perf_counter() - start_time}
    save(output / "summary.json", summary)
    return summary


def benchmark(directory, seed_count, training, testing, workers, regimes, seed_start=0):
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "training": training, "testing": testing,
                "seeds": seed_count, "seed_start": seed_start, "regimes": regimes}
    save(directory / "manifest.json", manifest)
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(run_lifetime, regime, seed, training, testing, directory / f"{regime}_s{seed:02d}")
                    for regime in regimes for seed in range(seed_start, seed_start + seed_count)]
            for job in as_completed(jobs):
                result = job.result()
                print(f'{result["regime"]} seed {result["seed"]}: '
                      f'{result["warehouse_first"]["success"]:.0%} first warehouse, '
                      f'{result["warehouse_return"]["success"]:.0%} return, '
                      f'{result["stages"][-1]["skill_library_size"]} saved skills', flush=True)
    except BaseException:
        manifest["status"] = "incomplete"
        save(directory / "manifest.json", manifest)
        raise
    manifest["status"] = "complete"
    save(directory / "manifest.json", manifest)
