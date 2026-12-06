"""Training rows. Unverified dreams and hindsight hints are refused."""

from __future__ import annotations

import random
from typing import Any

from hunch.records import EpisodeLog
from hunch.sleep.dream import Dream


def build_dataset(
    episodes: list[EpisodeLog],
    dreams: list[Dream],
    rehearsal: list[dict[str, Any]],
    *,
    rehearsal_frac: float,
    seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        if not episode.success:
            continue
        for step in episode.steps:
            if step.is_noop:
                continue
            rows.append(
                {
                    "example_id": f"{episode.episode_id}_t{step.t}",
                    "source": "success",
                    "weight": 1,
                    "verified": True,
                    "game_id": episode.game_id,
                    "task_type": episode.task_type,
                    "episode_id": episode.episode_id,
                    "prompt": f"Goal: {episode.task}\n{step.scene}",
                    "thought": step.thought,
                    "action": step.action,
                }
            )
    for dream in dreams:
        if not dream.verified:
            continue
        if "did not work" in dream.prompt:
            raise ValueError("refusing a dream whose prompt still contains the hindsight hint")
        rows.append(
            {
                "example_id": dream.dream_id,
                "source": "dream",
                "weight": 2,
                "verified": True,
                "game_id": dream.game_id,
                "task_type": dream.task_type,
                "episode_id": dream.source_episode,
                "prompt": dream.prompt,
                "thought": dream.thought,
                "action": dream.action,
            }
        )
    if any(row.get("verified") is False for row in rows):
        raise ValueError("unverified row reached the dataset")
    extra = _rehearsal(rehearsal, len(rows), rehearsal_frac, seed)
    for row in extra:
        if row.get("verified") is False:
            continue
        if "did not work" in str(row.get("prompt", "")):
            raise ValueError("refusing rehearsal text that still contains the hindsight hint")
        copied = dict(row)
        copied["source"] = "rehearsal"
        copied["verified"] = True
        rows.append(copied)
    return rows


def _rehearsal(
    rehearsal: list[dict[str, Any]], n_new: int, frac: float, seed: int
) -> list[dict[str, Any]]:
    usable = [row for row in rehearsal if row.get("verified") is True]
    if not usable or frac <= 0 or n_new <= 0:
        return []
    target = int(round(frac / (1.0 - frac) * n_new)) if frac < 1 else len(usable)
    rng = random.Random(seed)
    order = usable.copy()
    rng.shuffle(order)
    return order[:target]
