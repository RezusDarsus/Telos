"""Optional Gemini Robotics ER 2 hypothesis and bounded skill evaluator."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from robotics.gemini import ENDPOINT, MODEL

from .environment import ACTION_NAMES, NavigationEnv
from .learning import Learner, Skill, context
from .worlds import FAMILIES

SCHEMA = {"type": "object", "required": ["hypothesis", "actions"], "properties": {
    "hypothesis": {"type": "string"},
    "actions": {"type": "array", "minItems": 2, "maxItems": 5,
                "items": {"type": "integer", "minimum": 0, "maximum": len(ACTION_NAMES) - 1}},
}}


def proposal(payload, obs, family):
    reason = payload.get("hypothesis")
    actions = payload.get("actions")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("A testable hypothesis is required.")
    if not isinstance(actions, list) or not 2 <= len(actions) <= 5 or any(
            type(item) is not int or not 0 <= item < len(ACTION_NAMES) for item in actions):
        raise ValueError("The proposal must contain 2–5 supported primitive actions.")
    return Skill(tuple(actions), context(obs), family, MODEL, 0.0, 0)


def request_proposal(description, key):
    prompt = (
        "You are proposing a short action sequence for a safe virtual robot navigation experiment. "
        "Give one testable hypothesis and 2–5 actions by integer index. A deterministic simulator will "
        "compare your hypothesis with a frozen control policy. Available primitives: "
        f"{dict(enumerate(ACTION_NAMES))}. Normalized front lidar rays are -1 when unavailable. "
        f"Only this synthetic observation is provided: {json.dumps(description)}."
    )
    payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {
        "responseMimeType": "application/json", "responseJsonSchema": SCHEMA,
        "maxOutputTokens": 4096, "temperature": 0.25,
    }}
    request = Request(ENDPOINT, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urlopen(request, timeout=45) as response:
        result = json.load(response)
    parts = result["candidates"][0]["content"]["parts"]
    return json.loads("".join(part.get("text", "") for part in parts if not part.get("thought"))), result.get("usageMetadata", {})


def run(checkpoint, family, output):
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("Gemini Robotics ER 2 requires GEMINI_API_KEY or GOOGLE_API_KEY.")
    agent = Learner.load(checkpoint)
    from .environment import FEATURES
    holdouts = tuple(range(91_230_001, 91_230_007))
    env = NavigationEnv(family)
    obs, _ = env.reset(seed=91_200_099)
    payload, usage = request_proposal({"world_family": family, "features": dict(zip(FEATURES, obs.tolist()))}, key)
    candidate = proposal(payload, obs, family)
    evidence = agent.score_candidate(candidate, agent.checkpoints(family, holdouts, 0.75), 4)
    output.write_text(json.dumps({"model": MODEL, "hypothesis": payload["hypothesis"], "option": asdict(candidate),
                                  "comparison": evidence, "held_out_seeds": holdouts, "usage": usage}, indent=2),
                      encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.checkpoint, args.family, args.output)
