import json
from pathlib import Path
from random import Random

from .experiment import run_episode
from .knowledge import Memory
from .learning import Agent
from .twin import Scenario


def replay(path: Path) -> None:
    demo = json.loads((path / "demo.json").read_text(encoding="utf-8"))
    memory = Memory.load(path / "memory.json")
    agent = Agent.load(path / "policy.json", memory, Random(0))
    result = run_episode(agent, Scenario(**demo["scenario"]))
    if [list(point) for point in result["trace"]] != demo["trace"]:
        raise ValueError("Replay diverged from the saved trajectory")
    print(json.dumps({key: value for key, value in result.items() if key != "trace"}, indent=2))
