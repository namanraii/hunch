"""Rank the day by surprise and fill a replay set from fixed quotas."""

from __future__ import annotations

import math
from dataclasses import dataclass

from hunch.textutil import sha256_text


@dataclass(frozen=True)
class TriageEpisode:
    episode_id: str
    game_id: str
    task_type: str
    success: bool
    max_p_fail: float
    intervened: bool


@dataclass(frozen=True)
class ReplaySelection:
    ordered_ids: list[str]
    by_category: dict[str, list[str]]
    false_alarm_ids: list[str]


def episode_surprise(success: bool, max_p_fail: float) -> float:
    if not success:
        return 1.0 - max_p_fail
    return max_p_fail


def select_replay(
    episodes: list[TriageEpisode],
    *,
    replay_frac: float,
    quotas: dict[str, float],
    task_cap: float,
    false_alarm_tau: float,
    seed: int,
) -> ReplaySelection:
    buckets: dict[str, list[TriageEpisode]] = {name: [] for name in quotas}
    false_alarms: list[TriageEpisode] = []
    for episode in episodes:
        category = _category(episode, false_alarm_tau)
        if category == "false_alarm":
            false_alarms.append(episode)
        else:
            buckets[category].append(episode)
    for name in buckets:
        buckets[name].sort(key=lambda episode: _sort_key(episode, seed))
    false_alarms.sort(key=lambda episode: _sort_key(episode, seed))
    budget = int(round(replay_frac * len(episodes)))
    targets = _quota_counts(budget, quotas)
    limit = max(1, math.floor(task_cap * budget)) if budget else 1
    selected: list[TriageEpisode] = []
    by_category: dict[str, list[str]] = {}
    for name in ("blind", "caught", "saves", "clean"):
        if name not in buckets:
            continue
        picked = _round_robin(buckets[name], targets.get(name, 0), limit, selected)
        selected.extend(picked)
        by_category[name] = [episode.episode_id for episode in picked]
    if len(selected) < budget:
        chosen = {episode.episode_id for episode in selected}
        rest: list[TriageEpisode] = []
        for name in ("blind", "caught", "saves", "clean"):
            rest.extend(
                episode for episode in buckets.get(name, []) if episode.episode_id not in chosen
            )
        rest.sort(key=lambda episode: _sort_key(episode, seed))
        for episode in rest:
            if len(selected) >= budget:
                break
            if _count(selected, episode.task_type) + 1 > limit:
                continue
            selected.append(episode)
            by_category.setdefault("fill", []).append(episode.episode_id)
    return ReplaySelection(
        ordered_ids=[episode.episode_id for episode in selected],
        by_category=by_category,
        false_alarm_ids=[episode.episode_id for episode in false_alarms],
    )


def _category(episode: TriageEpisode, tau: float) -> str:
    if not episode.success and episode.max_p_fail < tau and not episode.intervened:
        return "blind"
    if not episode.success:
        return "caught"
    if episode.intervened:
        return "saves"
    if episode.max_p_fail >= tau:
        return "false_alarm"
    return "clean"


def _sort_key(episode: TriageEpisode, seed: int) -> tuple[float, str]:
    surprise = episode_surprise(episode.success, episode.max_p_fail)
    tie = sha256_text(f"{seed}:{episode.episode_id}")
    return (-surprise, tie)


def _quota_counts(budget: int, quotas: dict[str, float]) -> dict[str, int]:
    raw = {name: budget * weight for name, weight in quotas.items()}
    floors = {name: int(math.floor(value)) for name, value in raw.items()}
    leftover = budget - sum(floors.values())
    order = sorted(raw, key=lambda name: (-(raw[name] - floors[name]), name))
    for index in range(max(0, leftover)):
        floors[order[index % len(order)]] += 1
    return floors


def _round_robin(
    episodes: list[TriageEpisode],
    count: int,
    limit: int,
    already: list[TriageEpisode],
) -> list[TriageEpisode]:
    grouped: dict[str, list[TriageEpisode]] = {}
    for episode in episodes:
        grouped.setdefault(episode.task_type, []).append(episode)
    tasks = sorted(grouped)
    pointers = dict.fromkeys(tasks, 0)
    picked: list[TriageEpisode] = []
    while len(picked) < count and tasks:
        moved = False
        for task in tasks:
            if len(picked) >= count:
                break
            index = pointers[task]
            if index >= len(grouped[task]):
                continue
            pointers[task] = index + 1
            episode = grouped[task][index]
            if _count(already + picked, task) + 1 > limit:
                continue
            picked.append(episode)
            moved = True
        if not moved:
            break
    return picked


def _count(episodes: list[TriageEpisode], task_type: str) -> int:
    return sum(1 for episode in episodes if episode.task_type == task_type)
