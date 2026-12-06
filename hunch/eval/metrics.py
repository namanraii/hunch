"""Behavioral metrics for one list of episodes."""

from __future__ import annotations

from hunch.records import EpisodeLog


def success_rate(episodes: list[EpisodeLog]) -> float:
    if not episodes:
        return 0.0
    return sum(1.0 for episode in episodes if episode.success) / len(episodes)


def noop_rate(episodes: list[EpisodeLog]) -> float:
    steps = [step for episode in episodes for step in episode.steps]
    if not steps:
        return 0.0
    return sum(1.0 for step in steps if step.is_noop) / len(steps)


def loop_rate(episodes: list[EpisodeLog]) -> float:
    steps = [step for episode in episodes for step in episode.steps]
    if not steps:
        return 0.0
    return sum(1.0 for step in steps if step.is_loop) / len(steps)


def intervention_rate(episodes: list[EpisodeLog]) -> float:
    steps = [step for episode in episodes for step in episode.steps]
    if not steps:
        return 0.0
    return sum(1.0 for step in steps if step.intervention_level > 0) / len(steps)


def summarize(episodes: list[EpisodeLog]) -> dict[str, float | int]:
    return {
        "n_episodes": len(episodes),
        "n_steps": sum(episode.n_steps for episode in episodes),
        "success": success_rate(episodes),
        "noop_rate": noop_rate(episodes),
        "loop_rate": loop_rate(episodes),
        "intervention_rate": intervention_rate(episodes),
    }
