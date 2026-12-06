"""Programmatic skill skeletons. The model may word them later; it does not invent structure."""

from __future__ import annotations

import re
from collections import Counter

from hunch.envs.household import RECEPTACLE_NOUNS

_SLOT = re.compile(r"\b([a-z]+) (\d+)\b")


def templatize(action: str) -> str:
    def replace(match: re.Match[str]) -> str:
        noun = match.group(1)
        slot = "RECEPTACLE" if noun in RECEPTACLE_NOUNS else "OBJ"
        return slot

    return _SLOT.sub(replace, action.strip().lower())


def collapse_navigation(actions: list[str]) -> list[str]:
    collapsed: list[str] = []
    for action in actions:
        if action == "go to RECEPTACLE" and collapsed and collapsed[-1] == "go to RECEPTACLE":
            continue
        collapsed.append(action)
    return collapsed


def majority_template(trajectories: list[list[str]]) -> list[str]:
    templated = [
        tuple(collapse_navigation([templatize(action) for action in trajectory]))
        for trajectory in trajectories
        if trajectory
    ]
    if not templated:
        return []
    winner, _ = Counter(templated).most_common(1)[0]
    return list(winner)


def mine_pitfalls(noop_actions: list[str]) -> list[str]:
    notes: list[str] = []
    seen: set[str] = set()
    for action in noop_actions:
        text = action.strip().lower()
        note = ""
        if text.startswith("take "):
            note = "Open closed receptacles before taking."
        elif text.startswith("heat "):
            note = "Hold the object and open the microwave before heating."
        elif text.startswith("cool "):
            note = "Hold the object and open the fridge before cooling."
        elif text.startswith("clean "):
            note = "Hold the object at the sink before cleaning."
        elif text.startswith("put "):
            note = "Open closed receptacles before putting something in."
        elif text.startswith("go to"):
            note = "Only move to a known receptacle."
        if note and note not in seen:
            seen.add(note)
            notes.append(note)
    return notes


SKILL_NAMES = {
    "pick_and_place": "Pick then place",
    "heat": "Heat then place",
    "cool": "Cool then place",
    "clean": "Clean then place",
    "examine": "Find then examine",
    "pick_two": "Place both objects",
}
