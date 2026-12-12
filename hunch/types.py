"""Shared records. The agent-facing observation never includes legal actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

NOOP_OBSERVATION = "Nothing happens."


@dataclass(frozen=True)
class Obs:
    text: str
    task: str
    game_id: str
    task_type: str
    state_id: str


@dataclass(frozen=True)
class StepResult:
    observation: str
    reward: float
    done: bool
    is_noop: bool
    success: bool
    state_id: str


class Env(Protocol):
    def reset(self, game_id: str) -> Obs:
        """Start a game. The same id always rebuilds the same world."""

    def step(self, action: str) -> StepResult:
        """Apply one action. Invalid actions return the noop observation."""

    def replay(self, game_id: str, actions: list[str]) -> Obs:
        """Rebuild the state after a prefix. Used by dreaming."""


@dataclass
class ActResult:
    thought: str
    action: str
    hidden: np.ndarray | None
    tokens_in: int
    tokens_out: int
    logprobs: list[float]
    parse_ok: bool = True  # False when the reply had no usable `Action:` line
    raw: str = ""  # the generated text, for parse-failure forensics; never the prompt


class Policy(Protocol):
    @property
    def feature_dim(self) -> int:
        """Width of the pre-action feature vector."""

    def set_episode(self, seed: int) -> None:
        """Reset per-episode randomness. Safe to call again with the same seed."""

    def act(self, ctx: Context, want_hidden: bool = True) -> ActResult:
        """One thought and one action. Hidden states come from this same call."""

    def sample(self, ctx: Context, n: int, temperature: float) -> list[ActResult]:
        """Extra candidates for resample-and-rerank."""

    def embed_action(self, ctx: Context, action: str) -> np.ndarray:
        """Post-action features for one candidate."""

    def reflect(self, ctx: Context, max_tokens: int) -> str:
        """Short plan used by the L3 intervention."""


@dataclass(frozen=True)
class Risk:
    p_fail: float
    p_noop: float
    p_loop: float


class GutModel(Protocol):
    def pre(self, hidden: np.ndarray) -> Risk:
        """State-level risk before the action is committed."""

    def post(self, feats: np.ndarray) -> float:
        """No-op risk for one specific candidate action."""


@dataclass(frozen=True)
class Decision:
    level: int
    reason: str


@dataclass
class Context:
    task: str
    task_type: str
    window: int
    observation: str
    initial_observation: str
    game_id: str = ""
    history: list[tuple[str, str]] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    skill_ids: list[str] = field(default_factory=list)
    plan: str | None = None
    hint: str | None = None

    def append(self, action: str, observation: str) -> None:
        self.history.append((action, observation))
        self.observation = observation

    def world_observation(self) -> str:
        """Last real scene. A noop does not erase the room the agent is standing in."""
        if self.observation != NOOP_OBSERVATION:
            return self.observation
        for _, obs in reversed(self.history):
            if obs != NOOP_OBSERVATION:
                return obs
        return self.initial_observation

    def query(self) -> str:
        return f"{self.task}\n{self.world_observation()}"

    def recent_actions(self) -> list[str]:
        return [action for action, _ in self.history[-self.window :]]

    def loop_penalty(self, action: str) -> float:
        return 1.0 if action in self.recent_actions() else 0.0

    def render_history(self) -> str:
        pairs = self.history[-self.window :]
        if not pairs:
            return "(none)"
        lines = [f"> {action}\n{obs}" for action, obs in pairs]
        return "\n".join(lines)
