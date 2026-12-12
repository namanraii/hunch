"""Expert trajectories for the warm-start SFT, from ALFWorld's gold plans.

Every ALFWorld game file (`game.tw-pddl`) in a train trial folder ships a `walkthrough`:
the gold plan as TextWorld commands. Each plan is stepped through the real environment, and
every training example is the exact baseline prompt (`build_prompt`, same history window,
same scene line) at that step, with the expert command as the target. A plan that does not
win cleanly (any noop, or no win at the end) is dropped, never patched.

CPU only. torch / transformers are never imported here; the tokenizer is passed in.
"""

from __future__ import annotations

import json
import random
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from hunch.agent.prompts import build_prompt
from hunch.envs.alfworld_env import TASK_TYPES, GameEntry, data_root, normalize_action
from hunch.types import Context, Obs, StepResult

WINDOW = 8  # history window the baseline runner uses (scripts/spike_gpu.make_ctx)

_GO = re.compile(r"^go to (?P<r>.+)$")
_TAKE = re.compile(r"^take (?P<o>.+?) from (?P<r>.+)$")
_MOVE = re.compile(r"^move (?P<o>.+?) to (?P<r>.+)$")
_PREP = re.compile(r"^(?P<verb>heat|cool|clean) (?P<o>.+?) with (?P<r>.+)$")
_OPEN = re.compile(r"^open (?P<r>.+)$")
_CLOSE = re.compile(r"^close (?P<r>.+)$")
_USE = re.compile(r"^use (?P<r>.+)$")
_NUM = re.compile(r"\s+\d+$")


class StepEnv(Protocol):
    def reset(self, game_id: str) -> Obs: ...

    def step(self, action: str) -> StepResult: ...


def start_context(obs: Obs, window: int = WINDOW) -> Context:
    """Same context the baseline runner builds at reset."""
    return Context(
        task=obs.task,
        task_type=obs.task_type,
        window=window,
        observation=obs.text,
        initial_observation=obs.text,
        game_id=obs.game_id,
    )


def load_walkthrough(game_id: str, root: str | Path | None = None) -> list[str]:
    """The gold plan stored in the trial folder's game file."""
    path = data_root(root) / game_id
    data = json.loads(path.read_text())
    plan = data.get("walkthrough") or []
    return [normalize_action(str(step)) for step in plan]


def _base(name: str) -> str:
    return _NUM.sub("", name).strip()


def expert_thought(action: str, task: str) -> str:
    """A short, deterministic thought for one expert command. Never contains a pipe."""
    a = normalize_action(action)
    task_l = task.lower()
    if m := _GO.match(a):
        r = m.group("r")
        if _base(r) and _base(r) in task_l:
            return f"The task mentions {_base(r)}, so I go to {r}."
        return f"I should check {r} next."
    if m := _TAKE.match(a):
        return f"I see {m.group('o')} here, so I take it from {m.group('r')}."
    if m := _MOVE.match(a):
        return f"I am holding {m.group('o')}, so I put it in/on {m.group('r')}."
    if m := _PREP.match(a):
        return f"The task needs it, so I {m.group('verb')} {m.group('o')} with {m.group('r')}."
    if m := _OPEN.match(a):
        return f"{m.group('r').capitalize()} is closed, so I open it."
    if m := _CLOSE.match(a):
        return f"I close {m.group('r')}."
    if m := _USE.match(a):
        return f"I turn on {m.group('r')} to look at the object."
    return f"Next I {a}."


def format_target(thought: str, action: str) -> str:
    """The assistant reply in the template's format. `parse_reply` reads it back exactly."""
    return f"Thought: {thought}\nAction: {action}"


@dataclass
class ExpertExample:
    game_id: str
    task_type: str
    step: int
    prompt: str
    target: str
    action: str


@dataclass
class Trajectory:
    game_id: str
    task_type: str
    task: str
    plan: list[str]
    success: bool = False
    n_steps: int = 0
    noops: int = 0
    error: str | None = None
    examples: list[ExpertExample] = field(default_factory=list)


def extract_trajectory(
    env: StepEnv,
    game_id: str,
    plan: Sequence[str],
    *,
    scene_in_prompt: bool = True,
    window: int = WINDOW,
) -> Trajectory:
    """Step the gold plan through the env. One example per step, built before the step."""
    obs = env.reset(game_id)
    ctx = start_context(obs, window)
    traj = Trajectory(game_id=game_id, task_type=obs.task_type, task=obs.task, plan=list(plan))
    if not plan:
        traj.error = "empty walkthrough"
        return traj
    for index, action in enumerate(plan):
        prompt = build_prompt(ctx, scene_in_prompt)
        target = format_target(expert_thought(action, ctx.task), action)
        traj.examples.append(ExpertExample(game_id, obs.task_type, index, prompt, target, action))
        result = env.step(action)
        traj.n_steps += 1
        traj.noops += int(result.is_noop)
        ctx.append(action, result.observation)
        if result.success:
            traj.success = True
            break
    if traj.success and traj.n_steps < len(plan):
        traj.error = f"won after {traj.n_steps} of {len(plan)} plan steps"
    elif not traj.success:
        traj.error = "plan finished without a win"
    return traj


def clean(traj: Trajectory) -> bool:
    return traj.success and traj.noops == 0 and traj.n_steps == len(traj.plan)


@dataclass
class Collection:
    trajectories: list[Trajectory]
    rejected: list[dict[str, Any]]
    tried_by_type: dict[str, int]


def collect_expert(
    env: StepEnv,
    catalog: Iterable[GameEntry],
    *,
    per_type: int,
    seed: int,
    exclude: set[str],
    plan_for: Any = None,
    scene_in_prompt: bool = True,
    task_types: Sequence[str] = TASK_TYPES,
) -> Collection:
    """`per_type` clean expert trajectories per task type, train split only.

    Games in `exclude` (the evaluation pools) are never touched. Each type's pool is shuffled
    with `Random(seed)` and walked in order until `per_type` plans replay cleanly.
    """
    get_plan = plan_for or load_walkthrough
    entries = sorted(catalog, key=lambda e: e.game_id)
    rng = random.Random(seed)
    kept: list[Trajectory] = []
    rejected: list[dict[str, Any]] = []
    tried: dict[str, int] = {}
    for task_type in task_types:
        pool = [
            e
            for e in entries
            if e.split == "train" and e.task_type == task_type and e.game_id not in exclude
        ]
        rng.shuffle(pool)
        got = 0
        tried[task_type] = 0
        for entry in pool:
            if got >= per_type:
                break
            tried[task_type] += 1
            try:
                traj = extract_trajectory(
                    env, entry.game_id, get_plan(entry.game_id), scene_in_prompt=scene_in_prompt
                )
            except Exception as exc:  # noqa: BLE001 - a broken game is a rejection, not a crash
                rejected.append({"game_id": entry.game_id, "error": repr(exc)})
                continue
            if clean(traj):
                kept.append(traj)
                got += 1
            else:
                rejected.append(
                    {"game_id": entry.game_id, "error": traj.error, "noops": traj.noops}
                )
    return Collection(kept, rejected, tried)


def examples_of(trajs: Iterable[Trajectory]) -> list[ExpertExample]:
    return [ex for traj in trajs for ex in traj.examples]


def collection_stats(col: Collection) -> dict[str, Any]:
    exs = examples_of(col.trajectories)
    tried = sum(col.tried_by_type.values())
    steps = [t.n_steps for t in col.trajectories]
    verbs = Counter(ex.action.split(" ", 1)[0] for ex in exs)
    return {
        "trajectories": len(col.trajectories),
        "examples": len(exs),
        "by_type": {
            t: {
                "trajectories": sum(1 for x in col.trajectories if x.task_type == t),
                "examples": sum(1 for x in exs if x.task_type == t),
                "tried": col.tried_by_type.get(t, 0),
            }
            for t in col.tried_by_type
        },
        "tried": tried,
        "rejected": len(col.rejected),
        "gold_replay_success_rate": (len(col.trajectories) / tried) if tried else None,
        "plan_steps": {
            "mean": statistics.mean(steps) if steps else None,
            "median": statistics.median(steps) if steps else None,
            "max": max(steps) if steps else None,
        },
        "verbs": dict(verbs),
    }


def encode_example(tokenizer: Any, prompt: str, target: str) -> tuple[list[int], list[int]]:
    """(input_ids, labels) through the tokenizer's chat template; loss on the reply only.

    The prompt part is exactly the policy's `chat_text` (user turn plus generation prompt),
    so training sees the same tokens inference sees. Labels are -100 on the prompt.
    """
    user = [{"role": "user", "content": prompt}]
    prefix: str = tokenizer.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    full: str = tokenizer.apply_chat_template(
        user + [{"role": "assistant", "content": target}], tokenize=False
    )
    if not full.startswith(prefix):
        raise ValueError("chat template does not extend the generation prompt")
    reply = full[len(prefix) :]
    p_ids = list(tokenizer(prefix, add_special_tokens=False)["input_ids"])
    r_ids = list(tokenizer(reply, add_special_tokens=False)["input_ids"])
    return p_ids + r_ids, [-100] * len(p_ids) + r_ids


def to_jsonl(trajs: Iterable[Trajectory], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w") as handle:
        for traj in trajs:
            for ex in traj.examples:
                handle.write(json.dumps(asdict(ex)) + "\n")
                count += 1
    return count


def from_jsonl(path: Path) -> list[ExpertExample]:
    return [
        ExpertExample(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()
    ]
