"""Deterministic text household. No-op actions leave the state unchanged."""

from __future__ import annotations

from dataclasses import dataclass

from hunch.envs.household import (
    OBJECTS,
    OPENABLE,
    RECEPTACLES,
    GameSpec,
    make_spec,
    parse_action,
)
from hunch.textutil import sha256_text
from hunch.types import NOOP_OBSERVATION, Obs, StepResult


@dataclass
class World:
    location: str
    holding: str | None
    opened: set[str]
    obj_at: dict[str, str]
    heated: set[str]
    cleaned: set[str]
    cooled: set[str]
    examined: set[str]
    spec: GameSpec


def clone_world(world: World) -> World:
    return World(
        location=world.location,
        holding=world.holding,
        opened=set(world.opened),
        obj_at=dict(world.obj_at),
        heated=set(world.heated),
        cleaned=set(world.cleaned),
        cooled=set(world.cooled),
        examined=set(world.examined),
        spec=world.spec,
    )


def initial_world(spec: GameSpec) -> World:
    return World(
        location=spec.start_location,
        holding=None,
        opened=set(),
        obj_at=dict(spec.obj_locations),
        heated=set(),
        cleaned=set(),
        cooled=set(),
        examined=set(),
        spec=spec,
    )


def state_id(world: World) -> str:
    payload = (
        world.location,
        world.holding,
        tuple(sorted(world.opened)),
        tuple(sorted(world.obj_at.items())),
        tuple(sorted(world.heated)),
        tuple(sorted(world.cleaned)),
        tuple(sorted(world.cooled)),
        tuple(sorted(world.examined)),
    )
    return sha256_text(repr(payload))[:16]


def is_visible(world: World, obj: str) -> bool:
    if world.holding == obj:
        return True
    if world.obj_at.get(obj) != world.location:
        return False
    if world.location in OPENABLE and world.location not in world.opened:
        return False
    return True


def _tags(world: World, obj: str) -> str:
    labels: list[str] = []
    if obj in world.heated:
        labels.append("heated")
    if obj in world.cleaned:
        labels.append("clean")
    if obj in world.cooled:
        labels.append("cool")
    if not labels:
        return obj
    return f"{obj} ({', '.join(labels)})"


def render(world: World) -> str:
    visible = [
        _tags(world, obj)
        for obj in sorted(world.obj_at)
        if is_visible(world, obj) and world.holding != obj
    ]
    see = ", ".join(visible) if visible else "nothing"
    hold = _tags(world, world.holding) if world.holding else "nothing"
    extra = ""
    if world.location in OPENABLE:
        door = "open" if world.location in world.opened else "closed"
        extra = f" {world.location} is {door}."
    return f"You are at {world.location}. You see {see}. You are holding {hold}.{extra}"


def goal_met(world: World) -> bool:
    spec = world.spec
    if spec.task_type == "examine":
        return spec.objects[0] in world.examined
    if spec.task_type == "pick_two":
        return all(world.obj_at.get(obj) == spec.dest for obj in spec.objects)
    obj = spec.objects[0]
    if world.obj_at.get(obj) != spec.dest:
        return False
    if spec.task_type == "heat":
        return obj in world.heated
    if spec.task_type == "cool":
        return obj in world.cooled
    if spec.task_type == "clean":
        return obj in world.cleaned
    return True


def _known_object(name: str) -> bool:
    return name in OBJECTS


def _known_place(name: str) -> bool:
    return name in RECEPTACLES


def apply_action(world: World, action: str) -> tuple[World, bool]:
    """Return the next world and whether the action was a no-op."""
    parsed = parse_action(action)
    if parsed is None:
        return world, True
    kind, args = parsed
    nxt = clone_world(world)
    if kind == "go":
        dest = args[0]
        if not _known_place(dest):
            return world, True
        nxt.location = dest
        return nxt, False
    if kind == "open":
        place = args[0]
        if place not in OPENABLE or world.location != place or place in world.opened:
            return world, True
        nxt.opened.add(place)
        return nxt, False
    if kind == "close":
        place = args[0]
        if place not in OPENABLE or world.location != place or place not in world.opened:
            return world, True
        nxt.opened.discard(place)
        return nxt, False
    if kind == "take":
        obj, place = args
        if (
            not _known_object(obj)
            or world.holding is not None
            or world.location != place
            or world.obj_at.get(obj) != place
            or (place in OPENABLE and place not in world.opened)
        ):
            return world, True
        nxt.holding = obj
        del nxt.obj_at[obj]
        return nxt, False
    if kind == "put":
        obj, place = args
        if (
            world.holding != obj
            or not _known_place(place)
            or world.location != place
            or (place in OPENABLE and place not in world.opened)
        ):
            return world, True
        nxt.obj_at[obj] = place
        nxt.holding = None
        return nxt, False
    if kind == "heat":
        obj = args[0]
        if (
            world.holding != obj
            or world.location != "microwave 1"
            or "microwave 1" not in world.opened
        ):
            return world, True
        nxt.heated.add(obj)
        return nxt, False
    if kind == "cool":
        obj = args[0]
        if world.holding != obj or world.location != "fridge 1" or "fridge 1" not in world.opened:
            return world, True
        nxt.cooled.add(obj)
        return nxt, False
    if kind == "clean":
        obj = args[0]
        if world.holding != obj or world.location != "sinkbasin 1":
            return world, True
        nxt.cleaned.add(obj)
        return nxt, False
    if kind == "examine":
        obj = args[0]
        if not _known_object(obj) or not is_visible(world, obj):
            return world, True
        nxt.examined.add(obj)
        return nxt, False
    return world, True


class MockEnv:
    """In-memory household. `replay` rebuilds from the game id and the action prefix."""

    def __init__(self) -> None:
        self.world: World | None = None

    def reset(self, game_id: str) -> Obs:
        spec = make_spec(game_id)
        self.world = initial_world(spec)
        return self._obs()

    def step(self, action: str) -> StepResult:
        if self.world is None:
            raise RuntimeError("reset the environment before stepping")
        nxt, noop = apply_action(self.world, action)
        if noop:
            return StepResult(
                observation=NOOP_OBSERVATION,
                reward=0.0,
                done=False,
                is_noop=True,
                success=False,
                state_id=state_id(self.world),
            )
        self.world = nxt
        success = goal_met(self.world)
        return StepResult(
            observation=render(self.world),
            reward=1.0 if success else 0.0,
            done=success,
            is_noop=False,
            success=success,
            state_id=state_id(self.world),
        )

    def replay(self, game_id: str, actions: list[str]) -> Obs:
        self.reset(game_id)
        for action in actions:
            self.step(action)
        return self._obs()

    def _obs(self) -> Obs:
        if self.world is None:
            raise RuntimeError("reset the environment before reading it")
        spec = self.world.spec
        return Obs(
            text=render(self.world),
            task=spec.task,
            game_id=spec.game_id,
            task_type=spec.task_type,
            state_id=state_id(self.world),
        )
