"""Gemini Robotics ER 2 proposals for bounded simulator skills."""

import json
import os
from time import perf_counter
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from .learning import FEATURES, Skill

MODEL = "gemini-robotics-er-2-preview"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/" + MODEL + ":generateContent"
SCHEMA = {
    "type": "object",
    "required": ["hypothesis", "phases"],
    "properties": {
        "hypothesis": {"type": "string"},
        "phases": {"type": "array", "minItems": 1, "maxItems": 2, "items": {
            "type": "object", "required": ["weights", "duration"],
            "properties": {
                "weights": {"type": "array", "minItems": len(FEATURES), "maxItems": len(FEATURES),
                            "items": {"type": "number"}},
                "duration": {"type": "integer", "minimum": 2, "maximum": 5},
            },
        }},
    },
}


def available() -> bool:
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def validate_proposal(proposal: dict, label: str) -> Skill:
    if not isinstance(proposal, dict) or not isinstance(proposal.get("hypothesis"), str):
        raise ValueError("Gemini proposal requires a hypothesis")
    phases = proposal.get("phases")
    if not isinstance(phases, list) or not 1 <= len(phases) <= 2:
        raise ValueError("Gemini proposal requires one or two phases")
    validated = []
    for phase in phases:
        if not isinstance(phase, dict):
            raise ValueError("Invalid Gemini phase")
        weights, duration = phase.get("weights"), phase.get("duration")
        if (not isinstance(weights, list) or len(weights) != len(FEATURES)
                or any(type(value) not in (float, int) or not -3 <= value <= 4 for value in weights)
                or type(duration) is not int or not 2 <= duration <= 5):
            raise ValueError("Gemini phase exceeds the allowed skill bounds")
        validated.append((tuple(float(value) for value in weights), duration))
    return Skill(label, tuple(validated), (MODEL,))


def propose(context: dict, label: str) -> tuple[Skill, dict]:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY for a live Gemini benchmark.")
    prompt = (
        "Propose one navigation skill for a seeded grid-world research benchmark. This is a simulator. "
        "The separate action shield enforces obstacle and battery constraints. Each phase greedily "
        "selects an allowed primitive for its duration using a weighted score. The feature order is "
        f"{FEATURES}. Energy is already negated, clearance is divided by four, novelty rewards "
        "unvisited cells, and alignment measures whether the commanded heading faces the goal. "
        "Use weights from -3 to 4 and give a hypothesis that can be checked by paired rollouts. "
        f"Training context and prior experiment summaries: {json.dumps(context, ensure_ascii=True)}"
    )
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": SCHEMA,
                                 "maxOutputTokens": 4096, "temperature": 0.25}}
    request = Request(ENDPOINT, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "x-goog-api-key": key,
    })
    start = perf_counter()
    try:
        with urlopen(request, timeout=55) as response:
            payload = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"Gemini API returned HTTP {error.code}. Check access, quota, and model availability.") from None
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"Gemini request failed ({type(error).__name__}).") from None
    try:
        parts = payload["candidates"][0]["content"]["parts"]
        proposal = json.loads("".join(part.get("text", "") for part in parts if not part.get("thought")))
        skill = validate_proposal(proposal, label)
    except (IndexError, KeyError, TypeError, ValueError):
        raise RuntimeError("Gemini response did not contain a valid bounded skill proposal.") from None
    return skill, {"model": MODEL, "proposal": proposal, "usage": payload.get("usageMetadata", {}),
                   "latency_seconds": perf_counter() - start}
