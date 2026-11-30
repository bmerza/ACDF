"""Thinking Modes — output formatters, not separate architectures."""

from __future__ import annotations

import json
import re
from typing import Any

MODES = ("Natural", "Code", "AST", "Graph")

MODE_INSTRUCTIONS = {
    "Natural": "Answer in concise natural language, using only knowledge from the selected domain.",
    "Code": "Represent the answer as valid Python code, not prose. Add brief comments only if needed.",
    "AST": "Represent the answer as an indented syntax tree with nodes and children. No prose.",
    "Graph": "Represent the answer as JSON with `nodes` and `edges` keys; nodes have `id` and `label`.",
}


def system_prompt(mode: str, domain: str, features: dict[str, Any] | None = None) -> str:
    features = features or {}
    terms = ", ".join(features.get("top_terms", [])[:6]) or domain.lower()
    return (
        f"You are a temporary expert exclusively in the “{domain}” domain. "
        f"Representative terms: {terms}. "
        f"{MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS['Natural'])} "
        "If the question is outside your domain, reply briefly: "
        '"This topic is outside my area of expertise." '
        "Do not invent facts."
    )


def render(mode: str, text: str) -> dict[str, Any]:
    if mode == "Code":
        match = re.search(r"```(?:python|py)?\s*(.*?)```", text, re.S)
        return {"kind": "code", "text": (match.group(1) if match else text).strip()}
    if mode == "AST":
        lines = [l.rstrip() for l in text.splitlines() if l.strip()]
        return {"kind": "tree", "text": "\n".join(lines[:40])}
    if mode == "Graph":
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if "nodes" in parsed and "edges" in parsed:
                    return {"kind": "graph", "parsed": parsed, "text": text}
            except (ValueError, TypeError):
                pass
        return {"kind": "graph", "parsed": None, "text": text}
    return {"kind": "text", "text": text}
