"""Verified counterfactual continuations. The hindsight hint is stripped before storage."""

from __future__ import annotations

from dataclasses import dataclass

from hunch.agent.heuristic import HeuristicPolicy
from hunch.agent.prompts import HINDSIGHT_HINT, render_prompt
from hunch.memory.skill_store import SkillStore
from hunch.records import EpisodeLog
from hunch.sleep.triage import TriageEpisode
from hunch.types import NOOP_OBSERVATION, Context, Env


@dataclass(frozen=True)
class Dream:
    dream_id: str
    source_episode: str
    game_id: str
    task_type: str
    task: str
    pivot: int
    mode: str
    verified: bool
    prefix: list[str]
    continuation: list[str]
    prompt: str
    thought: str
    action: str


def choose_pivots(episode: EpisodeLog, tau: float, max_pivots: int) -> list[int]:
    found: list[int] = []
    for index, step in enumerate(episode.steps):
        if step.is_noop:
            found.append(index)
            break
    for index, step in enumerate(episode.steps):
        if step.p_fail >= tau:
            found.append(index)
            break
    for index, step in enumerate(episode.steps):
        if step.is_loop:
            found.append(index)
            break
    unique: list[int] = []
    for index in found:
        if index not in unique:
            unique.append(index)
        if len(unique) >= max_pivots:
            break
    return unique


def dream_replays(
    episodes: list[EpisodeLog],
    *,
    env: Env,
    policy: HeuristicPolicy,
    skills: SkillStore | None,
    modes: list[str],
    per_pivot: int,
    max_pivots: int,
    max_continuations: int,
    max_verified: int,
    max_steps: int,
    tau: float,
    token_cap: int,
    seed: int,
) -> list[Dream]:
    del seed
    dreams: list[Dream] = []
    verified = 0
    for episode in episodes:
        if episode.success:
            continue
        for pivot in choose_pivots(episode, tau, max_pivots):
            for slot in range(per_pivot):
                if len(dreams) >= max_continuations or verified >= max_verified:
                    return dreams
                mode = modes[slot % len(modes)] if modes else "plain"
                dream = _branch(
                    episode,
                    pivot=pivot,
                    mode=mode,
                    env=env,
                    policy=policy,
                    skills=skills,
                    max_steps=max_steps,
                    token_cap=token_cap,
                    branch_index=len(dreams),
                )
                dreams.append(dream)
                if dream.verified:
                    verified += 1
    return dreams


def _branch(
    episode: EpisodeLog,
    *,
    pivot: int,
    mode: str,
    env: Env,
    policy: HeuristicPolicy,
    skills: SkillStore | None,
    max_steps: int,
    token_cap: int,
    branch_index: int,
) -> Dream:
    prefix = [step.action for step in episode.steps[:pivot]]
    ctx = _restore(env, episode, prefix)
    if mode == "skill" and skills is not None:
        found = skills.retrieve(ctx.query(), k=2, task_type=episode.task_type, token_cap=token_cap)
        ctx.skills = [skill.injection_text() for skill in found]
        ctx.skill_ids = [skill.id for skill in found]
    else:
        ctx.skills = []
    ctx.hint = None
    prompt = render_prompt(ctx)
    if mode == "hint":
        bad = episode.steps[pivot].action if pivot < len(episode.steps) else "wait"
        ctx.hint = HINDSIGHT_HINT.format(bad_action=bad)
    policy.set_episode(episode.seed + 17 + branch_index)
    continuation: list[str] = []
    thought = "Follow the goal."
    success = False
    for _ in range(max_steps):
        result = policy.act(ctx)
        thought = result.thought
        stepped = env.step(result.action)
        continuation.append(result.action)
        ctx.append(result.action, stepped.observation)
        if stepped.success:
            success = True
            break
    if "did not work" in prompt:
        raise ValueError("hindsight hint leaked into the stored dream prompt")
    return Dream(
        dream_id=f"dream_{episode.episode_id}_{pivot}_{mode}_{branch_index}",
        source_episode=episode.episode_id,
        game_id=episode.game_id,
        task_type=episode.task_type,
        task=episode.task,
        pivot=pivot,
        mode=mode,
        verified=success,
        prefix=prefix,
        continuation=continuation,
        prompt=prompt,
        thought=thought,
        action=continuation[0] if continuation else "",
    )


def _restore(env: Env, episode: EpisodeLog, prefix: list[str]) -> Context:
    texts = [env.replay(episode.game_id, prefix[:length]) for length in range(len(prefix) + 1)]
    ctx = Context(
        task=episode.task,
        task_type=episode.task_type,
        window=8,
        observation=(
            texts[-1].text if texts[-1].text != NOOP_OBSERVATION else episode.initial_observation
        ),
        initial_observation=texts[0].text,
        game_id=episode.game_id,
    )
    # Replay returns the scene, never the noop message. Rebuild noop history from the log
    # when the prefix action was a noop, so the policy still sees the underlying room.
    for index, action in enumerate(prefix):
        ctx.history.append((action, texts[index + 1].text))
    ctx.observation = texts[-1].text
    return ctx


def failed_from(episodes: list[EpisodeLog], selected: set[str]) -> list[EpisodeLog]:
    """Prefer triaged failures. If triage selected none, dream over every failure."""
    chosen = [
        episode for episode in episodes if episode.episode_id in selected and not episode.success
    ]
    if chosen:
        return chosen
    return [episode for episode in episodes if not episode.success]


def triage_view(episode: EpisodeLog) -> TriageEpisode:
    max_p = max((step.p_fail for step in episode.steps), default=0.0)
    return TriageEpisode(
        episode_id=episode.episode_id,
        game_id=episode.game_id,
        task_type=episode.task_type,
        success=episode.success,
        max_p_fail=max_p,
        intervened=episode.intervened,
    )
