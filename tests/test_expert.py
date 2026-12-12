"""Warm-start data: the single-command template, expert targets, and trajectory extraction."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
from hunch.agent.expert import (
    Trajectory,
    clean,
    collect_expert,
    collection_stats,
    encode_example,
    expert_thought,
    extract_trajectory,
    format_target,
    from_jsonl,
    to_jsonl,
)
from hunch.agent.heuristic import parse_reply
from hunch.agent.prompts import TEMPLATE, TEMPLATE_HASH, build_prompt, render_prompt
from hunch.envs.alfworld_env import TASK_TYPES, GameEntry, task_type_from_folder
from hunch.textutil import sha256_text
from hunch.types import NOOP_OBSERVATION, Context, Obs, StepResult

# Phase 1 freeze: the scene line moved inside the hashed template. Probes pin this hash.
FROZEN_HASH = "d1af3a2c1eb56ae5a75fe0ca02344e936e0e6b08fd63a89dcc2751aaf7b25d88"
# The template adapter v0 was trained and re-measured on (scene appended outside it).
V0_HASH = "95b98f35ae201408f9316fa6361ed8b7652c816f2f4e9ca4d5d5af52bd1bbc38"
OLD_HASH = "9839516e72b183446942a91d0b5e671d57bac7e5e6236d0a2e16a94f88f70f52"

# Verbatim copy of the Phase 0 template and prompt builder (main at 92e7cb1). Do not edit.
V0_TEMPLATE = """You are an agent in a household text world. Goal: {task}
Skills you may use:
{skills_block}
Recent history:
{history}
Reply with one line of thought and one action in this format:
Thought: <short reasoning>
Action: <one command, for example: go to countertop 1>
"""


def v0_build_prompt(ctx: Context) -> str:
    skills = "\n".join(ctx.skills) if ctx.skills else "(none)"
    text = V0_TEMPLATE.format(task=ctx.task, skills_block=skills, history=ctx.render_history())
    if ctx.plan:
        text += f"Plan:\n{ctx.plan}\n"
    if ctx.hint:
        text += ctx.hint + "\n"
    text += f"Current observation:\n{ctx.world_observation()}\n"
    return text


ACTIONS = [
    "go to countertop 1",
    "go to sinkbasin 1",
    "take apple 1 from sinkbasin 1",
    "open fridge 1",
    "close fridge 1",
    "heat apple 1 with microwave 1",
    "cool apple 1 with fridge 1",
    "clean apple 1 with sinkbasin 1",
    "move apple 1 to countertop 2",
    "use desklamp 1",
    "look",
]


def test_template_shows_one_command_and_hash_is_pinned() -> None:
    action_lines = [line for line in TEMPLATE.splitlines() if line.startswith("Action:")]
    assert action_lines == ["Action: <one command, for example: go to countertop 1>"]
    assert " | " not in TEMPLATE
    assert TEMPLATE_HASH == FROZEN_HASH
    assert TEMPLATE_HASH not in {V0_HASH, OLD_HASH}
    assert sha256_text(V0_TEMPLATE) == V0_HASH  # the copy below is the one v0 saw


def _ctx() -> Context:
    return Context(
        task="heat some apple and put it in countertop",
        task_type="pick_heat_then_place_in_recep",
        window=8,
        observation="You are in the middle of a room.",
        initial_observation="You are in the middle of a room.",
    )


def test_scene_is_inside_the_template_and_cannot_be_turned_off() -> None:
    ctx = _ctx()
    assert build_prompt(ctx) == render_prompt(ctx)
    assert render_prompt(ctx).endswith("Current observation:\nYou are in the middle of a room.\n")
    ctx.append("dance", NOOP_OBSERVATION)
    assert render_prompt(ctx).endswith("You are in the middle of a room.\n")
    with pytest.raises(ValueError):
        build_prompt(ctx, False)


def _contexts() -> list[Context]:
    base = _ctx()
    noop = _ctx()
    noop.append("dance", NOOP_OBSERVATION)
    moved = _ctx()
    moved.append("go to countertop 1", "You arrive at countertop 1. You see a {brace} 1.")
    moved.append("dance", NOOP_OBSERVATION)
    long = _ctx()
    for index in range(12):  # past the 8-step window
        long.append(f"go to cabinet {index}", f"You arrive at cabinet {index}.")
    skilled = _ctx()
    skilled.skills = ["Check the fridge first.", "Heat with microwave 1."]
    planned = _ctx()
    planned.plan = "Find the apple. Heat it."
    hinted = _ctx()
    hinted.hint = "Note: at this point the action dance did not work. Try something different."
    both = _ctx()
    both.plan, both.hint = "p", "h"
    empty_task = Context(task="", task_type="", window=8, observation="", initial_observation="")
    return [base, noop, moved, long, skilled, planned, hinted, both, empty_task]


@pytest.mark.parametrize("index", range(9))
def test_render_prompt_is_byte_identical_to_the_v0_build_prompt(index: int) -> None:
    ctx = _contexts()[index]
    expected = v0_build_prompt(ctx)
    assert render_prompt(ctx) == expected
    assert render_prompt(ctx).encode("utf-8") == expected.encode("utf-8")
    assert build_prompt(ctx, True) == expected


@pytest.mark.parametrize("action", ACTIONS)
def test_expert_targets_parse_back_exactly(action: str) -> None:
    thought = expert_thought(action, "heat some apple and put it in countertop")
    assert "|" not in thought and "\n" not in thought
    parsed = parse_reply(format_target(thought, action))
    assert parsed.ok and not parsed.piped
    assert parsed.action == action
    assert parsed.thought == thought


class FakeEnv:
    """Tiny env: the plan wins only if it is followed exactly. Unknown actions noop."""

    def __init__(self, plans: dict[str, list[str]], broken: set[str] | None = None) -> None:
        self.plans = plans
        self.broken = broken or set()
        self.game = ""
        self.pos = 0

    def reset(self, game_id: str) -> Obs:
        self.game = game_id
        self.pos = 0
        task_type = task_type_from_folder(game_id.split("/")[2]) or ""
        return Obs("You are in a room.", "put a mug in shelf", game_id, task_type, "s0")

    def step(self, action: str) -> StepResult:
        plan = self.plans[self.game]
        if self.game in self.broken or self.pos >= len(plan) or action != plan[self.pos]:
            return StepResult(NOOP_OBSERVATION, 0.0, False, True, False, f"s{self.pos}")
        self.pos += 1
        won = self.pos == len(plan)
        return StepResult(f"You did {action}.", float(won), won, False, won, f"s{self.pos}")


def _gid(task_type: str, i: int) -> str:
    return f"json_2.1.1/train/{task_type}-Mug-None-Shelf-{i}/trial_x/game.tw-pddl"


def test_extract_trajectory_uses_the_baseline_prompt() -> None:
    gid = _gid("pick_and_place", 1)
    plan = ["go to shelf 1", "take mug 1 from shelf 1", "move mug 1 to shelf 2"]
    traj = extract_trajectory(FakeEnv({gid: plan}), gid, plan)
    assert clean(traj)
    assert [ex.step for ex in traj.examples] == [0, 1, 2]
    first, second = traj.examples[0], traj.examples[1]
    assert "Recent history:\n(none)" in first.prompt
    assert first.prompt.endswith("Current observation:\nYou are in a room.\n")
    assert "> go to shelf 1\nYou did go to shelf 1." in second.prompt
    assert second.prompt.endswith("Current observation:\nYou did go to shelf 1.\n")
    assert all(parse_reply(ex.target).action == ex.action for ex in traj.examples)


def test_noop_or_no_win_is_rejected() -> None:
    gid = _gid("pick_and_place", 2)
    plan = ["go to shelf 1", "take mug 1 from shelf 1"]
    traj = extract_trajectory(FakeEnv({gid: plan}, broken={gid}), gid, plan)
    assert not clean(traj) and traj.noops == 2 and traj.error
    empty = extract_trajectory(FakeEnv({gid: []}), gid, [])
    assert isinstance(empty, Trajectory) and not clean(empty)


def test_collect_expert_excludes_eval_games_and_balances_types(tmp_path: Path) -> None:
    catalog: list[GameEntry] = []
    plans: dict[str, list[str]] = {}
    for task_type in TASK_TYPES:
        folder = "pick_and_place_simple" if task_type == "pick_and_place" else task_type
        for i in range(6):
            gid = _gid(folder, i)
            catalog.append(GameEntry(gid, "train", task_type))
            plans[gid] = ["go to shelf 1", "move mug 1 to shelf 1"]
        catalog.append(
            GameEntry(_gid(folder, 99).replace("train", "valid_seen"), "valid_seen", task_type)
        )
    exclude = {e.game_id for e in catalog if e.game_id.endswith("-0/trial_x/game.tw-pddl")}
    broken = {_gid("look_at_obj_in_light", 1)}
    env = FakeEnv(plans, broken)
    col = collect_expert(
        env, catalog, per_type=3, seed=0, exclude=exclude, plan_for=lambda g: plans[g]
    )
    ids = {t.game_id for t in col.trajectories}
    assert not ids & exclude
    assert all("/train/" in g for g in ids)
    stats = collection_stats(col)
    assert all(v["trajectories"] == 3 for v in stats["by_type"].values())
    assert stats["examples"] == 36
    again = collect_expert(
        FakeEnv(plans, broken),
        catalog,
        per_type=3,
        seed=0,
        exclude=exclude,
        plan_for=lambda g: plans[g],
    )
    assert [t.game_id for t in again.trajectories] == [t.game_id for t in col.trajectories]
    path = tmp_path / "x.jsonl"
    assert to_jsonl(col.trajectories, path) == 36
    assert len(from_jsonl(path)) == 36


class FakeTokenizer:
    """Chat template like Qwen's, one token per character."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        text = "".join(f"<{m['role']}>{m['content']}</end>\n" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [ord(ch) for ch in text]}


def test_encode_example_masks_the_prompt() -> None:
    ids, labels = encode_example(FakeTokenizer(), "hi", "Thought: t\nAction: look")
    prefix = "<user>hi</end>\n<assistant>"
    assert len(ids) == len(labels)
    assert labels[: len(prefix)] == [-100] * len(prefix)
    reply = "".join(chr(x) for x in labels[len(prefix) :])
    assert reply == "Thought: t\nAction: look</end>\n"


@pytest.mark.skipif(
    importlib.util.find_spec("alfworld") is None or not os.environ.get("ALFWORLD_DATA"),
    reason="needs alfworld and ALFWORLD_DATA",
)
def test_gold_plans_replay_in_real_alfworld() -> None:
    from hunch.envs.alfworld_env import AlfworldEnv, build_catalog

    catalog = build_catalog()
    env = AlfworldEnv()
    col = collect_expert(env, catalog, per_type=1, seed=0, exclude=set())
    env.close()
    assert len(col.trajectories) == len(TASK_TYPES)
    assert not col.rejected
