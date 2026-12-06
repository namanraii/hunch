"""Turn verified trajectories into candidate skills, then A/B them before promotion."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from hunch.memory.abstraction import SKILL_NAMES, majority_template, mine_pitfalls
from hunch.memory.skill_store import Skill, SkillStore, skill_id_for
from hunch.records import EpisodeLog
from hunch.sleep.dream import Dream


def distill_skills(
    episodes: list[EpisodeLog],
    dreams: list[Dream],
    store: SkillStore,
    *,
    eval_rates: Callable[[list[str], str | None], tuple[float, float]],
    games_for: Callable[[str], list[str]],
    cycle: int,
    merge_cosine: float,
    decay: float,
    min_uses: int,
    cap: int,
) -> list[dict[str, Any]]:
    """Promote a skill only when it does not lower success or raise the no-op rate."""
    store.decay_and_cap(cycle, decay, min_uses, cap)
    grouped: dict[str, list[list[str]]] = {}
    evidence: dict[str, list[str]] = {}
    noops: dict[str, list[str]] = {}
    for episode in episodes:
        noops.setdefault(episode.task_type, []).extend(
            step.action for step in episode.steps if step.is_noop
        )
        if not episode.success:
            continue
        grouped.setdefault(episode.task_type, []).append([step.action for step in episode.steps])
        evidence.setdefault(episode.task_type, []).append(episode.episode_id)
    for dream in dreams:
        if not dream.verified:
            continue
        actions = [*dream.prefix, *dream.continuation]
        grouped.setdefault(dream.task_type, []).append(actions)
        evidence.setdefault(dream.task_type, []).append(dream.dream_id)
    reports: list[dict[str, Any]] = []
    for task_type, trajectories in sorted(grouped.items()):
        steps = majority_template(trajectories)
        if not steps:
            continue
        games = games_for(task_type)
        skill = Skill(
            id=skill_id_for(task_type, steps),
            name=SKILL_NAMES.get(task_type, task_type),
            task_type=task_type,
            trigger_text=f"When the task is {task_type.replace('_', ' ')}.",
            preconditions="The object is somewhere in the house.",
            steps=steps,
            pitfalls=mine_pitfalls(noops.get(task_type, [])),
            evidence_episode_ids=evidence.get(task_type, []),
            created_cycle=cycle,
            last_used_cycle=cycle,
            uses=0,
            successes_when_used=0,
            utility_ema=0.5,
            status="candidate",
        )
        if not games:
            reports.append(
                {
                    "id": skill.id,
                    "task_type": task_type,
                    "promoted": False,
                    "reason": "no games",
                }
            )
            continue
        with_success, with_noop = eval_rates(games, skill.injection_text())
        without_success, without_noop = eval_rates(games, None)
        skill.ab_with_success = with_success
        skill.ab_without_success = without_success
        skill.ab_with_noop = with_noop
        skill.ab_without_noop = without_noop
        promoted = with_success >= without_success and with_noop <= without_noop
        if promoted:
            store.add(skill, merge_cosine=merge_cosine)
        reports.append(
            {
                "id": skill.id,
                "name": skill.name,
                "task_type": task_type,
                "promoted": promoted,
                "steps": steps,
                "with_success": with_success,
                "without_success": without_success,
                "with_noop": with_noop,
                "without_noop": without_noop,
                "evidence": skill.evidence_episode_ids,
            }
        )
    store.decay_and_cap(cycle, decay, min_uses, cap)
    return reports
