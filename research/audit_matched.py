"""Replay the matched study's compact inference checkpoints without retraining."""

import argparse
import json
from pathlib import Path

import torch

from embodied.learning import Learner, Skill
from embodied.lifetime import seeds_for


def audit_pair(folder, seed, worlds):
    """Reconstruct each frozen controller and compare every saved endpoint."""
    arms = json.loads((folder / f"{seed}.json").read_text(encoding="utf-8"))
    if len(arms) != 2 or worlds != list(seeds_for(seed, "warehouse", "test", 10)):
        raise ValueError(f"Incorrect test allocation for seed {seed}")
    for arm, regime in zip(arms, ("lifelong", "primitive")):
        filename = f"{seed}_{regime}.pt"
        if arm["checkpoint"] != filename:
            raise ValueError(f"Expected {filename}")
        saved = torch.load(folder / filename, map_location="cpu", weights_only=True)
        if (saved["seed"], saved["regime"], saved["warehouse_hint"]) != (
                seed, regime, arm["stages"][0]["hint"]):
            raise ValueError(f"Wrong identity or calibration in {filename}")
        agent = Learner(seed + 281)
        agent.net.load_state_dict(saved["network"])
        agent.net.eval()
        agent.skills = [Skill(**skill) for skill in saved["skills"]]
        agent.blocked = set(saved["blocked"])
        modes = {"lifelong", "masked"} if regime == "lifelong" else {"primitive"}
        if set(arm["tests"]) != modes or (regime == "primitive" and agent.skills):
            raise ValueError(f"Unexpected test modes or skills in {filename}")
        for mode, records in arm["tests"].items():
            if [r["scenario_seed"] for r in records] != worlds:
                raise ValueError(f"Incorrect test maps in {filename} for {mode}")
            for record in records:
                world = record["scenario_seed"]
                actual = agent.episode("warehouse", world, saved["warehouse_hint"],
                                       primitives_only=mode != "lifelong")
                for field in ("success", "steps", "contacts", "option_calls"):
                    if actual[field] != record[field]:
                        raise ValueError(f"{filename} {mode} map {world} {field} mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("results/matched-training"))
    folder = parser.parse_args().folder
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["development"] or manifest["seeds"] != list(range(100, 146)):
        raise ValueError("Expected the complete main study with seeds 100 to 145")
    torch.set_num_threads(1)
    for seed in manifest["seeds"]:
        audit_pair(folder, seed, manifest["test_seed_lists"][str(seed)])
        print(f"Seed {seed} matched all 30 warehouse evaluations", flush=True)
    print("Verified 92 checkpoints and 1,380 evaluations across 46 paired seeds.")


if __name__ == "__main__":
    main()
