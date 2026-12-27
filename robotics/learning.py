"""Evolvable, bounded skill programs and semi-Markov Q-learning."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from math import sqrt
from random import Random

from .knowledge import Memory
from .twin import ACTIONS, Navigation, Transition, advance, manhattan

FEATURES = ("progress", "alignment", "novelty", "energy", "clearance", "motion", "forward")
BASE_RECIPE = (1.7, 0.65, 0.85, 0.55, 0.35, 0.55, 0.30)
GAMMA = 0.97


@dataclass(frozen=True)
class Skill:
    label: str
    # Each phase has a feature vector and bounded duration.
    phases: tuple[tuple[tuple[float, ...], int], ...]
    parents: tuple[str, ...] = ()


def random_phase(rng: Random) -> tuple[tuple[float, ...], int]:
    return tuple(round(rng.uniform(-0.8, 2.2), 3) for _ in FEATURES), rng.randint(2, 4)


def breed(rng: Random, label: str, parents: list[Skill], compose: bool) -> Skill:
    if not parents or rng.random() < 0.22:
        return Skill(label, tuple(random_phase(rng) for _ in range(2 if compose else 1)))
    first, second = rng.choices(parents, k=2)
    a, a_duration = rng.choice(first.phases)
    b, b_duration = rng.choice(second.phases)
    cut = rng.randrange(1, len(FEATURES))
    crossed = a[:cut] + b[cut:]
    mutated = tuple(round(max(-3.0, min(4.0, value + rng.gauss(0, 0.45))), 3) for value in crossed)
    phases = ((mutated, max(2, min(5, a_duration + rng.choice((-1, 0, 1))))),)
    if compose:
        phases += ((b, b_duration),)
    return Skill(label, phases, (first.label, second.label))


@dataclass(frozen=True)
class Priority:
    time: float = 1.0
    energy: float = 1.0
    caution: float = 1.0
    novelty: float = 1.0


PRIORITIES = {
    "low_battery": Priority(0.85, 2.5, 1.0, 0.7),
    "urgent": Priority(2.25, 0.75, 1.0, 0.5),
    "crowded": Priority(0.9, 1.0, 2.8, 0.8),
    "unfamiliar": Priority(0.8, 1.0, 1.1, 2.45),
}


def priority(env: Navigation, adaptive: bool) -> Priority:
    if not adaptive:
        return Priority()
    base = PRIORITIES.get(env.context, Priority())
    if env.battery < 9:
        return Priority(base.time, max(2.5, base.energy), base.caution, base.novelty)
    return base


def features(env: Navigation, action: str, memory: Memory) -> tuple[float, ...]:
    target, heading = env.pose_after(action)
    goal = env.world.goal
    distance = manhattan(target, goal)
    progress = manhattan(env.point, goal) - distance
    next_forward = advance(target, heading)
    aligned = distance - manhattan(next_forward, goal)
    if not env.world.inside(next_forward) or next_forward in env.world.walls:
        aligned -= 0.65
    material = env.world.terrain.get(target)
    motion = target != env.point
    energy = memory.estimate(material) * (1.22 if action == "backward" else 1.0)
    if not motion:
        energy = 0.10 if action == "stop" else 0.28
    clearance = min((manhattan(target, p) for p in env.forecast), default=4)
    return progress, aligned, float(target not in env.visited), -energy, min(4, clearance) / 4, float(motion), float(action == "forward")


def recipe_score(values: tuple[float, ...], recipe: tuple[float, ...], weights: Priority) -> float:
    adjustments = (weights.time, 1.0, weights.novelty, weights.energy, weights.caution, weights.time, 1.0)
    return sum(value * weight * adjustment for value, weight, adjustment in zip(values, recipe, adjustments))


def reward(event: Transition, weights: Priority) -> float:
    return (12 * event.success + 0.48 * event.progress + 0.12 * weights.novelty * event.novel
            - 0.11 * weights.time - 0.16 * weights.energy * event.energy
            - 0.24 * weights.caution * event.proximity - 1.0 * event.intervention)


class Agent:
    def __init__(self, memory: Memory, rng: Random, prior_policy: bool, adaptive: bool):
        self.memory = memory
        self.rng = rng
        self.prior_policy = prior_policy
        self.adaptive = adaptive
        self.skills: dict[str, Skill] = {}
        self.values: dict[tuple, float] = {}
        self.updates: dict[tuple, int] = {}

    def candidates(self, env: Navigation) -> tuple[str, ...]:
        safe = env.safe_actions()
        return safe + tuple(self.skills) if safe else ("stop",)

    def score(self, state: tuple, option: str, cache: dict) -> float:
        value = self.values.get((state, option), 0.0)
        if self.prior_policy and option in ACTIONS:
            value += 0.55 * cache[option]
        return value

    def scores(self, env: Navigation) -> tuple[tuple, list[tuple[str, float]]]:
        state = env.observation()
        options = self.candidates(env)
        weights = priority(env, self.adaptive)
        cache = {item: recipe_score(features(env, item, self.memory), BASE_RECIPE, weights)
                 for item in options if self.prior_policy and item in ACTIONS}
        return state, [(item, self.score(state, item, cache)) for item in options]

    def action_for(self, env: Navigation, recipe: tuple[float, ...]) -> str:
        safe = env.safe_actions()
        weights = priority(env, self.adaptive)
        return max(safe, key=lambda act: recipe_score(features(env, act, self.memory), recipe, weights),
                   default="stop")

    def update(self, state: tuple, option: str, total: float, discount: float, env: Navigation) -> None:
        key = (state, option)
        visits = self.updates.get(key, 0) + 1
        self.updates[key] = visits
        _, scores = (None, []) if env.done else self.scores(env)
        continuation = max((value for _, value in scores), default=0.0)
        old = self.values.get(key, 0.0)
        self.values[key] = old + 0.34 / sqrt(visits / 9 + 1) * (total + discount * continuation - old)

    def episode(self, env: Navigation, *, train: bool = False, epsilon: float = 0.0,
                candidate: Skill | None = None, tie_seed: int = 0) -> dict:
        ties = self.rng if train else Random(tie_seed)
        result = dict(success=0, steps=0, collisions=0, energy=0.0, shield=0,
                      near_hazard=0, reward=0.0, skill_calls=0, safety_stops=0, operator_actions=0)
        used_skills = set()
        trace = []
        while not env.done:
            if candidate:
                option = candidate.label
                plan = candidate.phases
            else:
                state, scores = self.scores(env)
                if epsilon and ties.random() < epsilon:
                    option = ties.choice(scores)[0]
                else:
                    best = max(value for _, value in scores)
                    option = ties.choice([item for item, value in scores if value == best])
                skill = self.skills.get(option)
                plan = skill.phases if skill else (((), 1),)
                if train:
                    start_bias = dict(scores)[option] - self.values.get((state, option), 0.0)
            if option not in ACTIONS:
                result["skill_calls"] += 1
                used_skills.add(option)
            discount, option_return = 1.0, 0.0
            for recipe, duration in plan:
                for _ in range(duration):
                    if env.done:
                        break
                    action = self.action_for(env, recipe) if recipe else option
                    weights = priority(env, self.adaptive)
                    if train:
                        target, _ = env.pose_after(action)
                        material = env.world.terrain.get(target)
                        if material is not None:
                            self.memory.beliefs[material].exposure += 1
                    safety_stop = not env.safe_actions()
                    event = env.step(action)
                    result["safety_stops"] += safety_stop
                    value = reward(event, weights)
                    option_return += discount * value
                    discount *= GAMMA
                    result["success"] = max(result["success"], int(event.success))
                    result["collisions"] += event.collision
                    result["shield"] += event.intervention
                    result["near_hazard"] += event.proximity
                    result["energy"] += event.energy
                    result["reward"] += value
                    trace.append((env.point[0], env.point[1], event.action, option))
            if train:
                self.update(state, option, option_return - start_bias, discount, env)
        result["steps"] = env.tick
        result["goal_distance"] = manhattan(env.point, env.world.goal)
        result["skills_used"] = sorted(used_skills)
        result["trace"] = trace
        return result

    def save(self, path: Path) -> None:
        payload = {
            "version": 1, "prior_policy": self.prior_policy, "adaptive": self.adaptive,
            "skills": [asdict(skill) for skill in self.skills.values()],
            "values": [[state, option, value, self.updates[(state, option)]]
                       for (state, option), value in self.values.items()],
        }
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, memory: Memory, rng: Random):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["version"] != 1:
            raise ValueError("Unknown policy file version")
        agent = cls(memory, rng, payload["prior_policy"], payload["adaptive"])
        for item in payload["skills"]:
            skill = Skill(item["label"], tuple((tuple(w), n) for w, n in item["phases"]), tuple(item["parents"]))
            agent.skills[skill.label] = skill
        for state, option, value, updates in payload["values"]:
            heading, bearing, forward, backward, obstacle, context = state
            key = ((heading, tuple(bearing), forward, backward, obstacle, context), option)
            agent.values[key] = value
            agent.updates[key] = updates
        return agent
