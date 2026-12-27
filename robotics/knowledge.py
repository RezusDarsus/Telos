"""Persistent empirical knowledge and simulator-controlled terrain experiments."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from random import Random

from .twin import Navigation, NOMINAL_ENERGY, Scenario, TERRAIN_ENERGY, World


@dataclass
class Belief:
    supplied: int | None
    cheaper: int = 0
    dearer: int = 0
    measured_energy: float = 0.0
    exposure: int = 0

    @property
    def observations(self) -> int:
        return self.cheaper + self.dearer

    @property
    def sign(self) -> int | None:
        if self.observations >= 2 and self.cheaper != self.dearer:
            return -1 if self.cheaper > self.dearer else 1
        return self.supplied

    @property
    def estimate(self) -> float:
        if self.observations >= 2:
            return self.measured_energy / self.observations
        return 1.0 + 0.42 * (self.supplied or 0)


@dataclass
class Memory:
    beliefs: list[Belief]
    experiments: list[dict] = field(default_factory=list)

    def estimate(self, material: int | None) -> float:
        return NOMINAL_ENERGY if material is None else self.beliefs[material].estimate

    def choose_experiment(self, rng: Random, targeted: bool) -> int:
        least_tested = min(belief.observations for belief in self.beliefs)
        eligible = [i for i, belief in enumerate(self.beliefs) if belief.observations == least_tested]
        if not targeted:
            return rng.choice(eligible)
        return max(eligible, key=lambda i: (self.beliefs[i].exposure, rng.random()))

    def run_experiment(self, material: int, seed: int, stage: int, *, learn: bool = True) -> None:
        scenario = Scenario(seed, "scatter", "normal", 4)
        start, target = (1, 1), (2, 1)
        treatment = Navigation(World(scenario, frozenset(), {target: material}, (), start, target))
        control = Navigation(World(scenario, frozenset(), {}, (), start, target))
        measured = treatment.step("forward").energy
        comparison = control.step("forward").energy
        belief = self.beliefs[material]
        before = belief.sign
        if learn:
            belief.cheaper += int(measured < comparison)
            belief.dearer += int(measured > comparison)
            belief.measured_energy += measured
        self.experiments.append({
            "stage": stage, "experiment_seed": seed, "material": material,
            "treatment_energy": measured, "control_energy": comparison,
            "before": before, "after": belief.sign, "twin_episodes": 2, "primitive_steps": 2,
        })
        if not learn:
            self.experiments[-1]["evidence_withheld"] = True

    def save(self, path: Path) -> None:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path):
        saved = json.loads(path.read_text(encoding="utf-8"))
        return cls([Belief(**item) for item in saved["beliefs"]], saved["experiments"])


def initial_memory(prior: str, seed: int) -> Memory:
    signs = [-1 if energy < NOMINAL_ENERGY else 1 for energy in TERRAIN_ENERGY]
    if prior == "none":
        return Memory([Belief(None) for _ in signs])
    rng = Random(seed)
    flipped = set(rng.sample(range(len(signs)), int(prior) // 10))
    return Memory([Belief(-value if index in flipped else value)
                   for index, value in enumerate(signs)])


def score_beliefs(memory: Memory) -> dict:
    truth = [-1 if energy < NOMINAL_ENERGY else 1 for energy in TERRAIN_ENERGY]
    wrong = [i for i, belief in enumerate(memory.beliefs)
             if belief.supplied is not None and belief.supplied != truth[i]]
    right = [i for i, belief in enumerate(memory.beliefs) if belief.supplied == truth[i]]
    return {
        "belief_accuracy": sum(b.sign == t for b, t in zip(memory.beliefs, truth)) / len(truth),
        "belief_coverage": sum(b.sign is not None for b in memory.beliefs) / len(truth),
        "wrong_priors": len(wrong),
        "correction_recall": (sum(memory.beliefs[i].sign == truth[i] for i in wrong) / len(wrong)
                              if wrong else None),
        "correct_prior_retention": (sum(memory.beliefs[i].sign == truth[i] for i in right) / len(right)
                                    if right else None),
        "experiments": len(memory.experiments),
    }
