"""Simulation experiment harness with paired seeds, frozen tests, and explicit budgets."""

from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
from random import Random
from time import perf_counter

from . import gemini
from .knowledge import initial_memory, score_beliefs
from .learning import BASE_RECIPE, Agent, Skill, breed
from .twin import CONTEXTS, Navigation, Scenario, build_world


@dataclass(frozen=True)
class Arm:
    uses_prior: bool = False
    evolution: bool = False
    library: bool = False
    correction: bool = False
    targeted: bool = True
    adaptive: bool = False
    transfer: bool = True
    compose: bool = True
    gemini: bool = False
    matched_probes: bool = False


ARMS = {
    "A": Arm(),
    "B": Arm(uses_prior=True),
    "C": Arm(evolution=True),
    "D-local": Arm(uses_prior=True, library=True),
    "D": Arm(uses_prior=True, library=True, gemini=True),
    "E": Arm(uses_prior=True, evolution=True, correction=True, adaptive=True),
    "E-live": Arm(uses_prior=True, evolution=True, correction=True, adaptive=True, gemini=True),
    "E-random": Arm(uses_prior=True, evolution=True, correction=True, targeted=False, adaptive=True),
    "E-static": Arm(uses_prior=True, evolution=True, correction=True),
    "E-fixed": Arm(uses_prior=True, evolution=True, adaptive=True),
    "E-reset": Arm(uses_prior=True, evolution=True, correction=True, adaptive=True, transfer=False),
    "E-single": Arm(uses_prior=True, evolution=True, correction=True, adaptive=True, compose=False),
    "E-no-evolution": Arm(uses_prior=True, library=True, correction=True, adaptive=True),
    "Library-static-fixed": Arm(uses_prior=True, library=True, matched_probes=True),
    "Library-static-updated": Arm(uses_prior=True, library=True, matched_probes=True, correction=True),
    "Library-adaptive-fixed": Arm(uses_prior=True, library=True, matched_probes=True, adaptive=True),
    "Library-adaptive-updated": Arm(uses_prior=True, library=True, matched_probes=True, correction=True, adaptive=True),
}
PRIORS = ("none", "0", "30", "50", "70", "100")
LOCAL_ARMS = ("A", "B", "C", "D-local", "E", "E-random", "E-static", "E-fixed",
              "E-reset", "E-single", "E-no-evolution")
GENERATIONS = 6
PROBE_PAIRS = 4
POPULATION = 3
SELECTION_MAPS = 2
VALIDATION_MAPS = 4
FIXED_SKILLS = (
    Skill("initial-progress", ((BASE_RECIPE, 3),)),
    Skill("initial-explore", (((0.75, 0.8, 1.65, 0.45, 0.6, 0.85, 0.35), 4),)),
)


def scenarios(seed: int, generation: int, split: str, count: int) -> list[Scenario]:
    base = (seed + 1) * 10_000_000
    offsets = {"train": 0, "selection": 100_000, "validation": 200_000,
               "retention": 300_000, "shift": 400_000, "unseen": 500_000}
    split_seed = base + offsets[split]
    if split in ("train", "selection", "validation"):
        split_seed += generation * 10_000
    layout = "scatter" if generation <= 3 else "rooms"
    if split in ("retention", "shift", "unseen"):
        layout = {"retention": "scatter", "shift": "rooms", "unseen": "crossings"}[split]
    return [Scenario(split_seed + i, layout, CONTEXTS[i % len(CONTEXTS)],
                     11 if split == "unseen" else 9) for i in range(count)]


@lru_cache(maxsize=4096)
def cached_world(scenario: Scenario):
    return build_world(scenario)


def utility(result: dict) -> float:
    return 15 * result["success"] - 0.11 * result["steps"] - 0.20 * result["energy"] - 0.15 * result["near_hazard"] - 20 * result["collisions"]


def run_episode(agent: Agent, scenario: Scenario, **kwargs) -> dict:
    return agent.episode(Navigation(cached_world(scenario)), tie_seed=scenario.seed + 101, **kwargs)


def run(seed: int, arm_name: str, prior: str, budget: int, eval_count: int, output: Path) -> dict:
    settings = ARMS[arm_name]
    effective_prior = prior if settings.uses_prior else "none"
    memory = initial_memory(effective_prior, seed)
    agent = Agent(memory, Random(seed * 11 + 30), settings.uses_prior,
                  settings.adaptive)
    evo_rng = Random(seed * 31 + 87)
    probe_rng = Random(seed * 37 + 12)
    probe_order = list(range(len(memory.beliefs)))
    if settings.matched_probes:
        probe_rng.shuffle(probe_order)
    lineage = []
    tested_population = []
    rows = []
    checkpoints = []
    promotions = []
    api_log = []
    demo = None
    total_train_episodes = total_train_steps = 0
    train_seconds = evaluation_seconds = 0.0

    for generation in range(1, GENERATIONS + 1):
        start = perf_counter()
        if generation == 4 and not settings.transfer:
            agent.values.clear()
            agent.updates.clear()
            agent.skills.clear()
            tested_population.clear()
        if generation == 1 and settings.library:
            agent.skills.update((skill.label, skill) for skill in FIXED_SKILLS)
        used = 0
        phase_steps = 0
        generated = []
        if settings.correction or settings.matched_probes:
            for index in range(PROBE_PAIRS):
                if settings.matched_probes:
                    probe_index = (generation - 1) * PROBE_PAIRS + index
                    material = probe_order[probe_index % len(probe_order)]
                else:
                    material = memory.choose_experiment(probe_rng, settings.targeted)
                memory.run_experiment(material, seed * 1000 + generation * 10 + index, generation,
                                      learn=settings.correction)
                used += 2
                phase_steps += 2

        if settings.evolution:
            for index in range(POPULATION):
                generated.append(breed(evo_rng, f"g{generation}-candidate{index}", tested_population,
                                       settings.compose and generation >= 5))
        if settings.gemini:
            proposal, log = gemini.propose({
                "generation": generation,
                "training_layout": "scatter" if generation <= 3 else "rooms",
                "material_estimates": [round(belief.estimate, 3) for belief in memory.beliefs],
                "previous_candidate_validations": promotions[-3:],
            }, f"g{generation}-gemini")
            api_log.append({"generation": generation, **log})
            if generated:
                generated[-1] = proposal
            else:
                generated.append(proposal)

        def trial(scenario: Scenario, role: str, skill: Skill | None = None,
                  learn: bool = False, epsilon: float = 0.0) -> dict:
            nonlocal used, phase_steps
            result = run_episode(agent, scenario, train=learn, epsilon=epsilon, candidate=skill)
            used += 1
            phase_steps += result["steps"]
            rows.append({"generation": generation, "split": role,
                         "scenario": asdict(scenario), "candidate": skill.label if skill else None,
                         **{key: value for key, value in result.items() if key != "trace"}})
            return result

        if generated:
            selection_maps = scenarios(seed, generation, "selection", SELECTION_MAPS)
            standings = []
            for candidate in generated:
                results = [trial(scenario, "selection", candidate) for scenario in selection_maps]
                standings.append((sum(map(utility, results)), candidate))
                lineage.append(asdict(candidate))
            standings.sort(key=lambda pair: pair[0], reverse=True)
            tested_population = [skill for _, skill in standings[:2]] + list(agent.skills.values())
            contender = standings[0][1]
            maps = scenarios(seed, generation, "validation", VALIDATION_MAPS)
            challengers = [trial(scenario, "candidate_validation", contender) for scenario in maps]
            incumbents = [trial(scenario, "incumbent_validation") for scenario in maps]
            difference = sum(utility(a) - utility(b) for a, b in zip(challengers, incumbents)) / len(maps)
            accepted = (difference > 0.20 and sum(r["success"] for r in challengers) >= sum(r["success"] for r in incumbents)
                        and not any(r["collisions"] for r in challengers))
            if accepted:
                agent.skills[contender.label] = contender
            promotions.append({"generation": generation, "candidate": contender.label,
                               "utility_delta": round(difference, 5), "accepted": accepted,
                               "paired_worlds": len(maps)})

        max_learning = budget - used
        for index, scenario in enumerate(scenarios(seed, generation, "train", budget)):
            if index >= max_learning:
                break
            epsilon = max(0.12, 0.42 - 0.05 * (generation - 1) - 0.06 * index / max_learning)
            trial(scenario, "train", learn=True, epsilon=epsilon)
        assert used == budget
        total_train_episodes += used
        total_train_steps += phase_steps
        train_seconds += perf_counter() - start

        checkpoint_start = perf_counter()
        for split in ("retention", "shift", "unseen"):
            for scenario in scenarios(seed, generation, split, eval_count):
                result = run_episode(agent, scenario)
                rows.append({"generation": generation, "split": split, "scenario": asdict(scenario),
                             "candidate": None, **{key: value for key, value in result.items() if key != "trace"}})
                if generation == GENERATIONS and split == "unseen":
                    if demo is None or utility(result) > demo["utility"]:
                        world = cached_world(scenario)
                        demo = {"utility": utility(result), "scenario": asdict(scenario), "trace": result["trace"],
                                "success": result["success"], "start": world.start, "goal": world.goal,
                                "walls": sorted(world.walls), "tracks": world.tracks}
        evaluation_seconds += perf_counter() - checkpoint_start
        checkpoints.append({"generation": generation, "twin_episodes": total_train_episodes,
                            "primitive_steps": total_train_steps, "library_size": len(agent.skills),
                            **score_beliefs(memory)})

    output.mkdir(parents=True, exist_ok=False)
    memory.save(output / "memory.json")
    agent.save(output / "policy.json")
    final_unseen = [row for row in rows if row["generation"] == GENERATIONS and row["split"] == "unseen"]
    use = Counter(skill for row in final_unseen for skill in row["skills_used"])
    summary = {
        "arm": arm_name, "seed": seed, "prior": prior, "effective_prior": effective_prior, "settings": asdict(settings),
        "training_seconds": train_seconds, "evaluation_seconds": evaluation_seconds,
        "train_episodes": total_train_episodes, "train_steps": total_train_steps,
        "checkpoints": checkpoints, "promotions": promotions, "generated_skills": len(lineage),
        "library": [asdict(skill) for skill in agent.skills.values()], "final_unseen_skill_usage": dict(use),
        "gemini": api_log,
    }
    for name, data in (("summary", summary), ("lineage", lineage), ("demo", demo)):
        (output / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    with (output / "episodes.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return summary
