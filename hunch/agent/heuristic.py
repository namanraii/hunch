"""Perfect search policy for the mock household, with a per-episode failure coin.

This is not the research model. It exists so the wake/sleep machinery can run on CPU.
`failure_prob` is the knob the mock trainer moves. Zero never fails. One always fails.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

import numpy as np

from hunch.agent.prompts import render_prompt
from hunch.envs.household import (
    OPENABLE,
    PREP_PLACE,
    PREP_TAG,
    PREP_VERB,
    RECEPTACLES,
)
from hunch.textutil import hash_embed
from hunch.types import NOOP_OBSERVATION, ActResult, Context

_OBS_RE = re.compile(
    r"^You are at (?P<loc>.+?)\. You see (?P<see>.+?)\. You are holding (?P<hold>.+?)\."
    r"(?: (?P<door>.+?) is (?P<state>open|closed)\.)?$"
)
_ITEM_RE = re.compile(r"^([a-z]+ \d+)(?: \(([^)]+)\))?$")
_GOAL_EXAMINE = re.compile(r"^look at ([a-z]+ \d+)$")
_GOAL_TWO = re.compile(r"^put ([a-z]+ \d+) and ([a-z]+ \d+) in/on ([a-z]+ \d+)$")
_GOAL_PREP = re.compile(r"^(heat|cool|clean) ([a-z]+ \d+) and put it in/on ([a-z]+ \d+)$")
_GOAL_PUT = re.compile(r"^put ([a-z]+ \d+) in/on ([a-z]+ \d+)$")


@dataclass(frozen=True)
class Goal:
    kind: str
    objects: tuple[str, ...]
    dest: str | None
    prep: str | None


@dataclass(frozen=True)
class ObsView:
    location: str
    visible: dict[str, frozenset[str]]
    holding: str | None
    holding_tags: frozenset[str]
    door_open: bool | None


def _split_items(text: str) -> list[str]:
    if text.strip() == "nothing":
        return []
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for char in text:
        if char == "(":
            depth += 1
            buf.append(char)
        elif char == ")":
            depth -= 1
            buf.append(char)
        elif char == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(char)
    if buf:
        parts.append("".join(buf).strip())
    return [part for part in parts if part]


def _parse_item(chunk: str) -> tuple[str, frozenset[str]]:
    match = _ITEM_RE.fullmatch(chunk.strip())
    if match is None:
        raise ValueError(f"cannot parse item {chunk!r}")
    tags: frozenset[str] = frozenset()
    if match.group(2):
        tags = frozenset(part.strip() for part in match.group(2).split(","))
    return match.group(1), tags


def parse_obs(text: str) -> ObsView:
    match = _OBS_RE.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"cannot parse observation {text!r}")
    visible: dict[str, frozenset[str]] = {}
    for chunk in _split_items(match.group("see")):
        name, tags = _parse_item(chunk)
        visible[name] = tags
    hold = match.group("hold")
    holding: str | None
    holding_tags: frozenset[str]
    if hold == "nothing":
        holding = None
        holding_tags = frozenset()
    else:
        holding, holding_tags = _parse_item(hold)
    door = match.group("state")
    door_open = None if door is None else door == "open"
    return ObsView(
        location=match.group("loc"),
        visible=visible,
        holding=holding,
        holding_tags=holding_tags,
        door_open=door_open,
    )


def parse_goal(task: str) -> Goal:
    text = task.strip()
    match = _GOAL_EXAMINE.fullmatch(text)
    if match:
        return Goal("examine", (match.group(1),), None, None)
    match = _GOAL_TWO.fullmatch(text)
    if match:
        return Goal("pick_two", (match.group(1), match.group(2)), match.group(3), None)
    match = _GOAL_PREP.fullmatch(text)
    if match:
        return Goal(match.group(1), (match.group(2),), match.group(3), match.group(1))
    match = _GOAL_PUT.fullmatch(text)
    if match:
        return Goal("pick_and_place", (match.group(1),), match.group(2), None)
    raise ValueError(f"cannot parse goal {task!r}")


def _scene_texts(ctx: Context) -> list[str]:
    texts = [ctx.initial_observation]
    texts.extend(obs for _, obs in ctx.history if obs != NOOP_OBSERVATION)
    world = ctx.world_observation()
    if world not in texts:
        texts.append(world)
    return texts


def remembered_locations(ctx: Context) -> dict[str, str]:
    found: dict[str, str] = {}
    for text in _scene_texts(ctx):
        view = parse_obs(text)
        for obj in view.visible:
            found[obj] = view.location
        if view.holding:
            found[view.holding] = view.location
    return found


def explored_places(ctx: Context) -> set[str]:
    found: set[str] = set()
    for text in _scene_texts(ctx):
        view = parse_obs(text)
        if view.door_open is False:
            continue
        found.add(view.location)
    return found


def _next_place(location: str, explored: set[str]) -> str:
    for place in RECEPTACLES:
        if place not in explored and place != location:
            return place
    for place in RECEPTACLES:
        if place != location:
            return place
    return location


def _plan_find(obj: str, view: ObsView, memory: dict[str, str], explored: set[str]) -> str:
    if obj in view.visible:
        return f"take {obj} from {view.location}"
    remembered = memory.get(obj)
    if remembered and remembered != view.location:
        return f"go to {remembered}"
    if view.door_open is False:
        return f"open {view.location}"
    return f"go to {_next_place(view.location, explored)}"


def _plan_place(obj: str, dest: str, view: ObsView) -> str:
    if view.location != dest:
        return f"go to {dest}"
    if dest in OPENABLE and view.door_open is False:
        return f"open {dest}"
    return f"put {obj} in/on {dest}"


def _plan_prep(obj: str, prep: str, view: ObsView) -> str:
    place = PREP_PLACE[prep]
    if view.location != place:
        return f"go to {place}"
    if place in OPENABLE and view.door_open is False:
        return f"open {place}"
    return PREP_VERB[prep].format(obj=obj)


def _already_placed(ctx: Context, obj: str, dest: str) -> bool:
    target = f"put {obj} in/on {dest}"
    return any(action == target and obs != NOOP_OBSERVATION for action, obs in ctx.history)


def decide(ctx: Context) -> str:
    goal = parse_goal(ctx.task)
    view = parse_obs(ctx.world_observation())
    memory = remembered_locations(ctx)
    explored = explored_places(ctx)
    if view.holding and view.holding not in goal.objects:
        if view.door_open is False:
            return f"open {view.location}"
        return f"put {view.holding} in/on {view.location}"
    if goal.kind == "examine":
        obj = goal.objects[0]
        if obj in view.visible or view.holding == obj:
            return f"examine {obj}"
        return _plan_find(obj, view, memory, explored)
    if goal.kind == "pick_two":
        dest = goal.dest or "countertop 1"
        remaining = [obj for obj in goal.objects if not _already_placed(ctx, obj, dest)]
        if view.holding in remaining:
            return _plan_place(view.holding, dest, view)
        target = remaining[0] if remaining else goal.objects[0]
        return _plan_find(target, view, memory, explored)
    obj = goal.objects[0]
    dest = goal.dest or "countertop 1"
    if view.holding == obj:
        if goal.prep and PREP_TAG[goal.prep] not in view.holding_tags:
            return _plan_prep(obj, goal.prep, view)
        return _plan_place(obj, dest, view)
    return _plan_find(obj, view, memory, explored)


class HeuristicPolicy:
    def __init__(self, failure_prob: float, seed: int, feature_dim: int = 32) -> None:
        self.failure_prob = failure_prob
        self.seed = seed
        self.feature_dim = feature_dim
        self._rng = random.Random(seed)
        self._fail_episode = False

    def set_episode(self, seed: int) -> None:
        rng = random.Random(seed)
        self._fail_episode = rng.random() < self.failure_prob
        self._rng = random.Random(seed + 1)

    def act(self, ctx: Context, want_hidden: bool = True) -> ActResult:
        action = "dance" if self._fail_episode else decide(ctx)
        thought = "Follow the goal."
        prompt = render_prompt(ctx)
        hidden = hash_embed(prompt, self.feature_dim) if want_hidden else None
        logprobs = [-0.2] * max(1, len(action.split()))
        return ActResult(
            thought=thought,
            action=action,
            hidden=hidden,
            tokens_in=token_count_prompt(prompt),
            tokens_out=len(thought.split()) + len(action.split()),
            logprobs=logprobs,
        )

    def sample(self, ctx: Context, n: int, temperature: float) -> list[ActResult]:
        drawn: list[ActResult] = []
        for _ in range(n):
            result = self.act(ctx)
            if not self._fail_episode and self._rng.random() < min(1.0, temperature) * 0.25:
                result = ActResult(
                    thought=result.thought,
                    action="dance",
                    hidden=result.hidden,
                    tokens_in=result.tokens_in,
                    tokens_out=result.tokens_out,
                    logprobs=result.logprobs,
                )
            drawn.append(result)
        return drawn

    def embed_action(self, ctx: Context, action: str) -> np.ndarray:
        return hash_embed(render_prompt(ctx) + "\n" + action, self.feature_dim)

    def reflect(self, ctx: Context, max_tokens: int) -> str:
        text = f"Goal: {ctx.task}. Unchecked rooms remain. Next: {decide(ctx)}."
        words = text.split()
        if len(words) > max_tokens:
            return " ".join(words[:max_tokens])
        return text


def token_count_prompt(prompt: str) -> int:
    return len(prompt.split())


class TransformersPolicy:
    """The GPU policy. Construction fails until the Phase 0 spike lands."""

    def __init__(self, model_name: str) -> None:
        raise RuntimeError(
            f"TransformersPolicy for {model_name} is not available in the CPU pipeline. "
            "Hidden states must come from the same forward pass as generation, so this "
            "class stays unwired until Qwen can be loaded on a T4."
        )
