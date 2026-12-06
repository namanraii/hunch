"""Grammar of the mock household. The research environment is still ALFWorld."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

OBJECTS: tuple[str, ...] = ("apple 1", "mug 1", "knife 1", "bread 1")
RECEPTACLES: tuple[str, ...] = (
    "countertop 1",
    "fridge 1",
    "microwave 1",
    "sinkbasin 1",
    "diningtable 1",
)
OPENABLE: frozenset[str] = frozenset({"fridge 1", "microwave 1"})
RECEPTACLE_NOUNS: frozenset[str] = frozenset(
    {"countertop", "fridge", "microwave", "sinkbasin", "diningtable"}
)
TASK_TYPES: tuple[str, ...] = (
    "pick_and_place",
    "heat",
    "cool",
    "clean",
    "examine",
    "pick_two",
)
PREP_PLACE: dict[str, str] = {
    "heat": "microwave 1",
    "cool": "fridge 1",
    "clean": "sinkbasin 1",
}
PREP_TAG: dict[str, str] = {"heat": "heated", "cool": "cool", "clean": "clean"}
PREP_VERB: dict[str, str] = {
    "heat": "heat {obj} with microwave 1",
    "cool": "cool {obj} with fridge 1",
    "clean": "clean {obj} with sinkbasin 1",
}

_ACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("go", re.compile(r"^go to (.+)$")),
    ("take", re.compile(r"^take (.+) from (.+)$")),
    ("put", re.compile(r"^put (.+) in/on (.+)$")),
    ("open", re.compile(r"^open (.+)$")),
    ("close", re.compile(r"^close (.+)$")),
    ("heat", re.compile(r"^heat (.+) with microwave 1$")),
    ("cool", re.compile(r"^cool (.+) with fridge 1$")),
    ("clean", re.compile(r"^clean (.+) with sinkbasin 1$")),
    ("examine", re.compile(r"^examine (.+)$")),
)


@dataclass(frozen=True)
class GameSpec:
    game_id: str
    split: str
    task_type: str
    task: str
    start_location: str
    dest: str | None
    objects: tuple[str, ...]
    obj_locations: tuple[tuple[str, str], ...]
    prep: str | None


def stable_seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")


def normalize_action(action: str) -> str:
    return " ".join(action.strip().lower().split())


def parse_action(action: str) -> tuple[str, tuple[str, ...]] | None:
    text = normalize_action(action)
    for kind, pattern in _ACTION_PATTERNS:
        match = pattern.fullmatch(text)
        if match:
            return kind, tuple(match.groups())
    return None


def goal_text(task_type: str, objs: tuple[str, ...], dest: str | None) -> str:
    if task_type == "examine":
        return f"look at {objs[0]}"
    if task_type == "pick_two":
        return f"put {objs[0]} and {objs[1]} in/on {dest}"
    if task_type == "heat":
        return f"heat {objs[0]} and put it in/on {dest}"
    if task_type == "cool":
        return f"cool {objs[0]} and put it in/on {dest}"
    if task_type == "clean":
        return f"clean {objs[0]} and put it in/on {dest}"
    return f"put {objs[0]} in/on {dest}"


def make_spec(game_id: str) -> GameSpec:
    """Layout is a pure function of the game id. Splits differ only by that id."""
    split, index_text = game_id.rsplit("-", 1)
    index = int(index_text)
    rng = random.Random(stable_seed(game_id))
    task_type = TASK_TYPES[index % len(TASK_TYPES)]
    shuffled = list(OBJECTS)
    rng.shuffle(shuffled)
    locations: dict[str, str] = {}
    dest: str | None
    prep: str | None
    chosen: tuple[str, ...]
    if task_type == "examine":
        chosen = (shuffled[0],)
        dest = None
        prep = None
        start = "countertop 1"
        locations[chosen[0]] = start
        for extra in shuffled[1:]:
            locations[extra] = rng.choice(RECEPTACLES)
    elif task_type == "pick_two":
        chosen = (shuffled[0], shuffled[1])
        dest = rng.choice(RECEPTACLES)
        prep = None
        start = rng.choice(RECEPTACLES)
        for obj in OBJECTS:
            options = [place for place in RECEPTACLES if place != dest]
            locations[obj] = rng.choice(options)
    else:
        chosen = (shuffled[0],)
        dest = rng.choice(RECEPTACLES)
        prep = task_type if task_type in PREP_PLACE else None
        start = rng.choice(RECEPTACLES)
        for obj in OBJECTS:
            if obj == chosen[0]:
                options = [place for place in RECEPTACLES if place != dest]
            else:
                options = list(RECEPTACLES)
            locations[obj] = rng.choice(options)
    ordered = tuple(sorted(locations.items()))
    return GameSpec(
        game_id=game_id,
        split=split,
        task_type=task_type,
        task=goal_text(task_type, chosen, dest),
        start_location=start,
        dest=dest,
        objects=chosen,
        obj_locations=ordered,
        prep=prep,
    )


def split_game_ids(pool_size: int, canary: int, dev: int) -> dict[str, list[str]]:
    train_ids = [f"train-{i:04d}" for i in range(pool_size)]
    width = dev
    return {
        "canary": train_ids[:canary],
        "dev": train_ids[canary : canary + dev],
        "train": train_ids[canary + dev :],
        "seen": [f"seen-{i:04d}" for i in range(width)],
        "unseen": [f"unseen-{i:04d}" for i in range(width)],
    }


def take_games(pool: list[str], n: int, seed: int, cursor: int) -> tuple[list[str], int]:
    """Walk a seeded shuffle. The cursor makes days disjoint until the pool wraps."""
    if not pool or n <= 0:
        return [], cursor
    rng = random.Random(seed)
    order = pool.copy()
    rng.shuffle(order)
    chosen: list[str] = []
    index = cursor
    while len(chosen) < n:
        chosen.append(order[index % len(order)])
        index += 1
    return chosen, index
