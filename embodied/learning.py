"""Replay-based PyTorch RL with bounded options learned from executed primitives."""

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
from random import Random
from statistics import mean

import numpy as np
import torch
from torch import nn

from .environment import CONTROLS, FEATURES, NavigationEnv

PRIMITIVES = len(CONTROLS)
OPTION_SLOTS = 8
ACTIONS = PRIMITIVES + OPTION_SLOTS
DISCOUNT = 0.98
TRIGGER = (0, 1, 8, 6, 19, 20, 21)


def context(obs):
    return tuple(round(float(obs[index]), 3) for index in TRIGGER)


@dataclass(frozen=True)
class Skill:
    actions: tuple[int, ...]
    context: tuple[float, ...]
    source: str
    creation: str
    evidence: float
    trials: int

    def eligible(self, obs) -> bool:
        return sum((obs[index] - value) ** 2 for index, value in zip(TRIGGER, self.context)) <= 1.15


class Learner:
    def __init__(self, seed: int, capacity=24_000):
        torch.manual_seed(seed)
        self.rng = Random(seed)
        self.net = nn.Sequential(nn.Linear(len(FEATURES), 72), nn.ReLU(), nn.Linear(72, 72),
                                 nn.ReLU(), nn.Linear(72, ACTIONS))
        self.target = deepcopy(self.net)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.0008)
        self.buffer = deque(maxlen=capacity)
        self.skills: list[Skill] = []
        self.examples = deque(maxlen=1600)
        self.blocked: set[int] = set()
        self.updates = self.decisions = 0

    def mask(self, obs, primitives_only=False, ignore_blocks=False):
        allowed = np.ones(ACTIONS, dtype=np.bool_)
        allowed[PRIMITIVES:] = False
        if not primitives_only:
            for index, skill in enumerate(self.skills):
                if (ignore_blocks or index not in self.blocked) and skill.eligible(obs):
                    allowed[PRIMITIVES + index] = True
        return allowed

    def choose(self, obs, epsilon=0.0, *, primitives_only=False):
        allowed = self.mask(obs, primitives_only)
        if epsilon and self.rng.random() < epsilon:
            return int(self.rng.choice(np.flatnonzero(allowed)))
        with torch.inference_mode():
            scores = self.net(torch.from_numpy(obs)).numpy()
        return int(np.argmax(np.where(allowed, scores, -np.inf)))

    def train(self):
        if len(self.buffer) < 64:
            return
        sample = self.rng.sample(list(self.buffer), 64)
        obs, action, reward, continuation, discount, mask = zip(*sample)
        state = torch.from_numpy(np.stack(obs))
        next_state = torch.from_numpy(np.stack(continuation))
        selected = self.net(state).gather(1, torch.tensor(action).long().unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            available = torch.from_numpy(np.stack(mask))
            best = self.net(next_state).masked_fill(~available, -torch.inf).argmax(1, keepdim=True)
            future = self.target(next_state).gather(1, best).squeeze(1)
            desired = torch.tensor(reward, dtype=torch.float32) + torch.tensor(discount, dtype=torch.float32) * future
        loss = torch.nn.functional.smooth_l1_loss(selected, desired)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 3.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % 120 == 0:
            self.target.load_state_dict(self.net.state_dict())

    def episode(self, family, seed, mobility, *, epsilon=0.0, learn=False, primitives_only=False, capture=False):
        env = NavigationEnv(family)
        obs, _ = env.reset(seed=seed, options={"mobility_hint": mobility})
        history, frames = [], []
        if capture:
            frames.append({"action": None, "skill": None, "sensors": obs.tolist(), **env.frame()})
        total_reward, option_calls, charge_steps = 0.0, 0, 0
        used = set()
        while not (env.terminated or env.truncated):
            state = obs
            action = self.choose(obs, epsilon, primitives_only=primitives_only)
            index = action - PRIMITIVES
            sequence = self.skills[index].actions if index >= 0 else (action,)
            elapsed, trajectory_reward = 0, 0.0
            if index >= 0:
                option_calls += 1
                used.add(index)
            for primitive in sequence:
                prior = env.charge_total
                old = obs
                obs, reward, terminated, truncated, _ = env.step(primitive)
                trajectory_reward += DISCOUNT ** elapsed * reward
                total_reward += reward
                elapsed += 1
                charge_steps += env.charge_total > prior
                if learn:
                    history.append((context(old), primitive, reward))
                if capture:
                    frames.append({"action": primitive, "skill": index if index >= 0 else None,
                                   "sensors": obs.tolist(), **env.frame()})
                if terminated or truncated:
                    break
            if learn:
                continuation = 0.0 if env.terminated else DISCOUNT ** elapsed
                self.buffer.append((state, action, trajectory_reward, obs, continuation, self.mask(obs, primitives_only)))
                self.decisions += 1
                if self.decisions % 5 == 0:
                    self.train()
        if learn:
            self.mine(history, family)
        return {**env.info(), "reward": total_reward, "option_calls": option_calls, "options_used": sorted(used),
                "charge_steps": charge_steps, "frames": frames}

    def mine(self, history, family):
        windows = []
        for start in range(0, len(history) - 2, 3):
            for size in (2, 3, 5):
                window = history[start:start + size]
                if len(window) != size:
                    continue
                score = mean(reward for _, _, reward in window)
                if score > 0.032:
                    sequence = tuple(action for _, action, _ in window)
                    windows.append((score, sequence, window[0][0], family))
        self.examples.extend(sorted(windows, reverse=True)[:11])

    def checkpoints(self, family, seeds, mobility):
        starts = []
        for seed in seeds:
            env = NavigationEnv(family)
            obs, _ = env.reset(seed=seed, options={"mobility_hint": mobility})
            for tick in range(43):
                if tick % 8 == 0:
                    starts.append((deepcopy(env), obs))
                obs, _, done, timeout, _ = env.step(self.choose(obs, primitives_only=True))
                if done or timeout:
                    break
        return starts

    def score_candidate(self, skill, starts, minimum):
        deltas, impacts, gains = [], [], []
        for env, obs in starts:
            if not skill.eligible(obs):
                continue
            candidate = deepcopy(env)
            baseline = deepcopy(env)
            candidate_reward, baseline_reward = 0.0, 0.0
            fallback = obs
            for action in skill.actions:
                if not (candidate.terminated or candidate.truncated):
                    _, reward, _, _, _ = candidate.step(action)
                    candidate_reward += reward
                if not (baseline.terminated or baseline.truncated):
                    fallback, reward, _, _, _ = baseline.step(self.choose(fallback, primitives_only=True))
                    baseline_reward += reward
            deltas.append(candidate_reward - baseline_reward)
            impacts.append(candidate.contacts - baseline.contacts)
            gains.append(candidate.charge_total - baseline.charge_total)
            if len(deltas) >= 12:
                break
        if len(deltas) < minimum:
            return None
        return {"difference": mean(deltas), "contacts": sum(impacts), "charge_delta": mean(gains),
                "trials": len(deltas), "wins": sum(value > 0.015 for value in deltas)}

    def discover(self, family, selection_seeds, validation_seeds, mobility):
        if not self.examples:
            return {"accepted": False, "reason": "No positive trajectory segments"}
        selection = self.checkpoints(family, selection_seeds, mobility)
        candidates = []
        unique = set()
        elite = sorted(self.examples, reverse=True)[:76]
        # Keep samples across different trigger states and sequence lengths.
        for _, actions, trigger, source in self.rng.sample(elite, min(28, len(elite))):
            key = (actions, tuple(round(x, 1) for x in trigger))
            if key in unique:
                continue
            unique.add(key)
            candidates.append(Skill(actions, trigger, source, "trajectory", 0.0, 0))
            if len(candidates) >= 10:
                break
        if len(elite) > 1:
            for _ in range(4):
                first, second = self.rng.sample(elite, 2)
                _, a, trigger, source = first
                _, b, _, _ = second
                sequence = list(a[:len(a) // 2] + b[len(b) // 2:])[:5]
                sequence[self.rng.randrange(len(sequence))] = self.rng.randrange(PRIMITIVES)
                candidates.append(Skill(tuple(sequence), trigger, source, "crossover/mutation", 0.0, 0))
        scored = [(measurement["difference"], proposal) for proposal in candidates
                  if (measurement := self.score_candidate(proposal, selection, 3)) and measurement["contacts"] <= 0]
        if not scored:
            return {"accepted": False, "reason": "No eligible candidate", "proposed": len(candidates)}
        proposal = max(scored, key=lambda item: item[0])[1]
        validation = self.checkpoints(family, validation_seeds, mobility)
        evidence = self.score_candidate(proposal, validation, 4)
        accepted = bool(evidence and evidence["difference"] > 0.06 and evidence["contacts"] <= 0
                        and evidence["wins"] >= max(2, evidence["trials"] // 3)
                        and len(self.skills) < OPTION_SLOTS
                        and all(skill.actions != proposal.actions for skill in self.skills))
        if accepted:
            self.skills.append(Skill(proposal.actions, proposal.context, proposal.source, proposal.creation,
                                     evidence["difference"], evidence["trials"]))
        return {"accepted": accepted, "proposed": len(candidates), "candidate": asdict(proposal),
                "validation": evidence}

    def check_transfer(self, family, seeds, mobility):
        self.blocked.clear()
        if not self.skills:
            return []
        starts = self.checkpoints(family, seeds, mobility)
        results = []
        for index, skill in enumerate(self.skills):
            evidence = self.score_candidate(skill, starts, 4)
            if evidence:
                if evidence["difference"] < -0.13 or evidence["contacts"] > 2:
                    self.blocked.add(index)
                results.append({"skill": index, "blocked": index in self.blocked, **evidence})
        return results

    def save(self, path):
        records = list(self.buffer)
        replay = ({"obs": torch.from_numpy(np.stack([row[0] for row in records])),
                   "action": [row[1] for row in records], "reward": [row[2] for row in records],
                   "next": torch.from_numpy(np.stack([row[3] for row in records])),
                   "discount": [row[4] for row in records],
                   "mask": torch.from_numpy(np.stack([row[5] for row in records]))} if records else None)
        torch.save({"network": self.net.state_dict(), "target": self.target.state_dict(),
                    "optimizer": self.optimizer.state_dict(), "skills": [asdict(skill) for skill in self.skills],
                    "blocked": sorted(self.blocked), "rng": self.rng.getstate(), "replay": replay,
                    "examples": list(self.examples), "updates": self.updates, "decisions": self.decisions}, path)

    @classmethod
    def load(cls, path, seed=0):
        data = torch.load(path, map_location="cpu", weights_only=True)
        agent = cls(seed)
        agent.net.load_state_dict(data["network"])
        agent.target.load_state_dict(data["target"])
        agent.optimizer.load_state_dict(data["optimizer"])
        agent.skills = [Skill(**skill) for skill in data["skills"]]
        agent.blocked = set(data["blocked"])
        agent.rng.setstate(data["rng"])
        agent.examples.extend(data["examples"])
        agent.updates, agent.decisions = data["updates"], data["decisions"]
        if data["replay"]:
            replay = data["replay"]
            agent.buffer.extend(zip(replay["obs"].numpy(), replay["action"], replay["reward"],
                                    replay["next"].numpy(), replay["discount"], replay["mask"].numpy()))
        return agent
