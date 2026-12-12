"""Episode records shared by wake, sleep, and the dashboard."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPISODE_FIELDS = (
    "episode_id",
    "game_id",
    "task_type",
    "task",
    "split",
    "seed",
    "condition",
    "cycle",
    "adapter_id",
    "probe_id",
    "skill_version",
    "success",
    "n_steps",
    "tokens_total",
    "initial_observation",
)

STEP_FIELDS = (
    "episode_id",
    "t",
    "action",
    "thought",
    "observation",
    "scene",
    "is_noop",
    "is_loop",
    "success",
    "state_id",
    "p_fail",
    "p_noop",
    "p_loop",
    "p_post",
    "intervention_level",
    "intervention_reason",
    "n_candidates",
    "tokens_in",
    "tokens_out",
    "latency_ms",
    "skills_injected",
    "skill_ids",
    "prompt_hash",
    "feature_ref",
    "parse_ok",
    "raw_text",
)


@dataclass
class StepLog:
    t: int
    action: str
    thought: str
    observation: str
    scene: str
    is_noop: bool
    is_loop: bool
    success: bool
    state_id: str
    p_fail: float
    p_noop: float
    p_loop: float
    p_post: float | None
    intervention_level: int
    intervention_reason: str
    n_candidates: int
    tokens_in: int
    tokens_out: int
    latency_ms: float
    skills_injected: list[str]
    skill_ids: list[str]
    prompt_hash: str
    pre_feature: np.ndarray
    post_feature: np.ndarray
    parse_ok: bool = True
    raw_text: str = ""


@dataclass
class EpisodeLog:
    episode_id: str
    game_id: str
    task_type: str
    task: str
    split: str
    seed: int
    condition: str
    cycle: int
    adapter_id: str | None
    probe_id: str | None
    skill_version: int
    success: bool
    initial_observation: str
    steps: list[StepLog] = field(default_factory=list)

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    @property
    def tokens_total(self) -> int:
        return sum(step.tokens_in + step.tokens_out for step in self.steps)

    @property
    def intervened(self) -> bool:
        return any(step.intervention_level > 0 for step in self.steps)


def episode_record(episode: EpisodeLog) -> dict[str, object]:
    record: dict[str, object] = {
        "episode_id": episode.episode_id,
        "game_id": episode.game_id,
        "task_type": episode.task_type,
        "task": episode.task,
        "split": episode.split,
        "seed": episode.seed,
        "condition": episode.condition,
        "cycle": episode.cycle,
        "adapter_id": episode.adapter_id,
        "probe_id": episode.probe_id,
        "skill_version": episode.skill_version,
        "success": episode.success,
        "n_steps": episode.n_steps,
        "tokens_total": episode.tokens_total,
        "initial_observation": episode.initial_observation,
    }
    _require(record, EPISODE_FIELDS)
    return record


def step_record(episode: EpisodeLog, step: StepLog) -> dict[str, object]:
    record: dict[str, object] = {
        "episode_id": episode.episode_id,
        "t": step.t,
        "action": step.action,
        "thought": step.thought,
        "observation": step.observation,
        "scene": step.scene,
        "is_noop": step.is_noop,
        "is_loop": step.is_loop,
        "success": step.success,
        "state_id": step.state_id,
        "p_fail": step.p_fail,
        "p_noop": step.p_noop,
        "p_loop": step.p_loop,
        "p_post": step.p_post,
        "intervention_level": step.intervention_level,
        "intervention_reason": step.intervention_reason,
        "n_candidates": step.n_candidates,
        "tokens_in": step.tokens_in,
        "tokens_out": step.tokens_out,
        "latency_ms": step.latency_ms,
        "skills_injected": step.skills_injected,
        "skill_ids": step.skill_ids,
        "prompt_hash": step.prompt_hash,
        "feature_ref": f"{episode.episode_id}.npz",
        "parse_ok": step.parse_ok,
        "raw_text": step.raw_text,
    }
    _require(record, STEP_FIELDS)
    return record


def _require(record: dict[str, object], fields: tuple[str, ...]) -> None:
    missing = [name for name in fields if name not in record]
    if missing:
        raise ValueError(f"record missing {missing}")
