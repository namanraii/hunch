"""Labels come only from the environment. Nothing here asks a human."""

from __future__ import annotations

from hunch.types import NOOP_OBSERVATION


def is_noop_observation(observation: str) -> bool:
    return observation == NOOP_OBSERVATION


def is_loop_step(
    action: str,
    state_id: str,
    previous_actions: list[str],
    previous_states: list[str],
    window: int,
) -> bool:
    return action in previous_actions[-window:] or state_id in previous_states[-window:]


def episode_failed(success: bool) -> bool:
    return not success
