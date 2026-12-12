"""Lock-step rollouts. Early finishers drop out of the batch."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from hunch.agent.heuristic import HeuristicPolicy
from hunch.agent.prompts import TEMPLATE_HASH
from hunch.config import WakeCfg
from hunch.envs.household import stable_seed
from hunch.envs.mock_env import MockEnv
from hunch.gut.labels import is_loop_step
from hunch.memory.skill_store import SkillStore
from hunch.records import EpisodeLog, StepLog
from hunch.types import NOOP_OBSERVATION, ActResult, Context, Decision, Env, Policy, Risk
from hunch.wake.controller import Controller


@dataclass
class RolloutConfig:
    max_steps: int
    loop_window: int
    wake: WakeCfg
    feature_dim: int
    condition: str
    cycle: int
    adapter_id: str | None
    probe_id: str | None
    skill_version: int
    token_cap: int
    split: str
    online_episodes: int = 0


@dataclass
class _Session:
    game_id: str
    seed: int
    env: Env
    ctx: Context
    controller: Controller
    steps: list[StepLog]
    recent_actions: list[str]
    recent_states: list[str]
    done: bool = False
    success: bool = False
    t: int = 0


def run_batch(
    game_ids: list[str],
    *,
    policy: HeuristicPolicy,
    gut: object,
    skills: SkillStore | None,
    rollout: RolloutConfig,
    base_seed: int,
    parallel: int,
    env_factory: Callable[[], Env] = MockEnv,
    skill_override: list[str] | None = None,
    on_batch: Callable[[list[str]], None] | None = None,
) -> list[EpisodeLog]:
    logs: list[EpisodeLog] = []
    width = max(1, parallel)
    for start in range(0, len(game_ids), width):
        chunk = game_ids[start : start + width]
        logs.extend(
            _lockstep(
                chunk,
                policy=policy,
                gut=gut,
                skills=skills,
                rollout=rollout,
                base_seed=base_seed,
                env_factory=env_factory,
                skill_override=skill_override,
                on_batch=on_batch,
                episode_offset=len(logs),
            )
        )
    return logs


def _lockstep(
    game_ids: list[str],
    *,
    policy: HeuristicPolicy,
    gut: object,
    skills: SkillStore | None,
    rollout: RolloutConfig,
    base_seed: int,
    env_factory: Callable[[], Env],
    skill_override: list[str] | None,
    on_batch: Callable[[list[str]], None] | None,
    episode_offset: int,
) -> list[EpisodeLog]:
    sessions = [
        _open_session(
            game_id,
            skills=skills,
            rollout=rollout,
            seed=stable_seed(f"{base_seed}:{rollout.cycle}:{game_id}"),
            skill_override=skill_override,
            env_factory=env_factory,
        )
        for game_id in game_ids
    ]
    while any(not session.done for session in sessions):
        active = [session for session in sessions if not session.done]
        if on_batch is not None:
            on_batch([session.game_id for session in active])
        chosen = [_choose(session, policy, gut, skills, rollout) for session in active]
        for session, choice in zip(active, chosen, strict=True):
            _apply(session, choice, rollout)
    logs = [_finish(session, rollout) for session in sessions]
    _online_update(gut, logs, rollout, episode_offset)
    return logs


def _open_session(
    game_id: str,
    *,
    skills: SkillStore | None,
    rollout: RolloutConfig,
    seed: int,
    skill_override: list[str] | None,
    env_factory: Callable[[], Env],
) -> _Session:
    env = env_factory()
    obs = env.reset(game_id)
    ctx = Context(
        task=obs.task,
        task_type=obs.task_type,
        window=rollout.wake.history_window,
        observation=obs.text,
        initial_observation=obs.text,
        game_id=game_id,
    )
    if skill_override is not None:
        ctx.skills = list(skill_override)
    elif skills is not None and rollout.wake.k_start > 0:
        found = skills.retrieve(
            ctx.query(),
            k=rollout.wake.k_start,
            task_type=obs.task_type,
            token_cap=rollout.token_cap,
        )
        ctx.skills = [skill.injection_text() for skill in found]
        ctx.skill_ids = [skill.id for skill in found]
    return _Session(
        game_id=game_id,
        seed=seed,
        env=env,
        ctx=ctx,
        controller=Controller(rollout.wake),
        steps=[],
        recent_actions=[],
        recent_states=[],
    )


@dataclass
class _Choice:
    action: str
    result: ActResult
    decision: Decision
    risk: Risk
    n_candidates: int
    p_post: float | None
    post_feature: np.ndarray
    latency_ms: float = 0.0


def _choose(
    session: _Session,
    policy: HeuristicPolicy,
    gut: object,
    skills: SkillStore | None,
    rollout: RolloutConfig,
) -> _Choice:
    policy.set_episode(session.seed)
    result = policy.act(session.ctx, want_hidden=True)
    hidden = result.hidden if result.hidden is not None else np.zeros(policy.feature_dim)
    risk = _pre(gut, hidden)
    decision = session.controller.decide(risk)
    action = result.action
    n_candidates = 1
    p_post: float | None = None
    level = decision.level
    reason = decision.reason
    if level == 1 and skills is not None:
        found = skills.retrieve(
            session.ctx.query(),
            k=rollout.wake.k_nudge,
            task_type=session.ctx.task_type,
            token_cap=rollout.token_cap,
            avoid=session.ctx.recent_actions(),
        )
        session.ctx.skills = [skill.injection_text() for skill in found]
        session.ctx.skill_ids = [skill.id for skill in found]
        result = policy.act(session.ctx, want_hidden=True)
        action = result.action
    elif level == 2:
        pool = [
            result,
            *policy.sample(session.ctx, rollout.wake.n_cands, rollout.wake.sample_temperature),
        ]
        scored: list[tuple[float, ActResult, float]] = []
        for candidate in pool:
            post_features = policy.embed_action(session.ctx, candidate.action)
            post = _post(gut, post_features)
            penalty = session.ctx.loop_penalty(candidate.action)
            score = post + rollout.wake.loop_penalty_weight * penalty
            scored.append((score, candidate, post))
        best_index = min(range(len(scored)), key=lambda index: scored[index][0])
        best_score, best, p_post = scored[best_index]
        action = best.action
        result = best
        n_candidates = len(pool)
        if (
            rollout.wake.escalate_l2
            and 3 in rollout.wake.levels
            and best_score >= rollout.wake.tau_on["l2"]
        ):
            session.ctx.plan = policy.reflect(session.ctx, max_tokens=60)
            result = policy.act(session.ctx, want_hidden=True)
            action = result.action
            level = 3
            reason = "l2_escalate"
    elif level == 3:
        session.ctx.plan = policy.reflect(session.ctx, max_tokens=60)
        result = policy.act(session.ctx, want_hidden=True)
        action = result.action
    return _Choice(
        action=action,
        result=result,
        decision=Decision(level, reason),
        risk=risk,
        n_candidates=n_candidates,
        p_post=p_post,
        post_feature=policy.embed_action(session.ctx, action),
    )


def _apply(session: _Session, choice: _Choice, rollout: RolloutConfig) -> None:
    scene = session.ctx.world_observation()
    stepped = session.env.step(choice.action)
    loop = is_loop_step(
        choice.action,
        stepped.state_id,
        session.recent_actions,
        session.recent_states,
        rollout.loop_window,
    )
    hidden = choice.result.hidden
    pre = hidden if hidden is not None else np.zeros(rollout.feature_dim, dtype=np.float32)
    post = choice.post_feature
    session.steps.append(
        StepLog(
            t=session.t,
            action=choice.action,
            thought=choice.result.thought,
            observation=stepped.observation,
            scene=scene,
            is_noop=stepped.is_noop,
            is_loop=loop,
            success=stepped.success,
            state_id=stepped.state_id,
            p_fail=choice.risk.p_fail,
            p_noop=choice.risk.p_noop,
            p_loop=choice.risk.p_loop,
            p_post=choice.p_post,
            intervention_level=choice.decision.level,
            intervention_reason=choice.decision.reason,
            n_candidates=choice.n_candidates,
            tokens_in=choice.result.tokens_in,
            tokens_out=choice.result.tokens_out,
            latency_ms=choice.latency_ms,
            skills_injected=list(session.ctx.skills),
            skill_ids=list(session.ctx.skill_ids),
            prompt_hash=TEMPLATE_HASH,
            pre_feature=np.asarray(pre, dtype=np.float32),
            post_feature=np.asarray(post, dtype=np.float32),
            parse_ok=choice.result.parse_ok,
            raw_text=choice.result.raw,
        )
    )
    session.recent_actions.append(choice.action)
    session.recent_states.append(stepped.state_id)
    session.ctx.append(choice.action, stepped.observation)
    session.t += 1
    if stepped.success:
        session.success = True
    if stepped.success or session.t >= rollout.max_steps:
        session.done = True
    if stepped.observation == NOOP_OBSERVATION and not stepped.is_noop:
        raise RuntimeError("noop text and flag diverged")


def episode_slug(game_id: str) -> str:
    """File-safe id. ALFWorld ids are paths (`json_2.1.1/train/<task>/<trial>/game.tw-pddl`)."""
    return game_id.removesuffix("/game.tw-pddl").replace("/", "__")


def _finish(session: _Session, rollout: RolloutConfig) -> EpisodeLog:
    close = getattr(session.env, "close", None)
    if callable(close):
        close()
    return EpisodeLog(
        episode_id=f"ep_c{rollout.cycle}_{episode_slug(session.game_id)}_{session.seed}",
        game_id=session.game_id,
        task_type=session.ctx.task_type,
        task=session.ctx.task,
        split=rollout.split,
        seed=session.seed,
        condition=rollout.condition,
        cycle=rollout.cycle,
        adapter_id=rollout.adapter_id,
        probe_id=rollout.probe_id,
        skill_version=rollout.skill_version,
        success=session.success,
        initial_observation=session.ctx.initial_observation,
        steps=session.steps,
    )


def _online_update(
    gut: object, logs: list[EpisodeLog], rollout: RolloutConfig, offset: int
) -> None:
    observe = getattr(gut, "observe_outcome", None)
    refit = getattr(gut, "refit_online", None)
    if not callable(observe):
        return
    for index, episode in enumerate(logs):
        label = 0 if episode.success else 1
        for step in episode.steps:
            observe(step.p_fail, label)
        seen = offset + index + 1
        if rollout.online_episodes and seen == rollout.online_episodes and callable(refit):
            refit()


def _pre(gut: object, hidden: np.ndarray) -> Risk:
    pre = getattr(gut, "pre", None)
    if not callable(pre):
        return Risk(0.0, 0.0, 0.0)
    risk = pre(hidden)
    if isinstance(risk, Risk):
        return risk
    return Risk(0.0, 0.0, 0.0)


def _post(gut: object, feats: np.ndarray) -> float:
    post = getattr(gut, "post", None)
    if not callable(post):
        return 0.0
    value = post(feats)
    return float(value) if isinstance(value, (int, float)) else 0.0


def run_stream(
    game_ids: list[str],
    *,
    policy: Policy,
    gut: object,
    rollout: RolloutConfig,
    base_seed: int,
    width: int,
    env_factory: Callable[[], Env],
    on_episode: Callable[[EpisodeLog], None],
    stream_seed: int,
) -> int:
    """Un-intervened rollouts with continuous batching. Returns the number of finished games.

    Up to `width` games are in flight; a finished game hands its episode to `on_episode`
    at once and its slot is refilled from the queue. A policy with `act_batch` gets one
    left-padded generate call per step for every live game; hidden states come from that
    call. Without `act_batch` (the CPU heuristic) games are stepped one by one.
    The gut must be off: any intervention decision is an error here.
    """
    if rollout.wake.levels:
        raise ValueError("run_stream is the un-intervened path; wake.levels must be empty")
    queue = deque(game_ids)
    live: list[_Session] = []
    finished = 0
    policy.set_episode(stream_seed)
    batch_act = getattr(policy, "act_batch", None)
    clear_cache = getattr(policy, "clear_step_cache", None)

    def refill() -> None:
        while len(live) < max(1, width) and queue:
            game_id = queue.popleft()
            live.append(
                _open_session(
                    game_id,
                    skills=None,
                    rollout=rollout,
                    seed=stable_seed(f"{base_seed}:{rollout.cycle}:{game_id}"),
                    skill_override=None,
                    env_factory=env_factory,
                )
            )

    refill()
    while live:
        start = time.perf_counter()
        if callable(batch_act):
            results: list[ActResult] = batch_act(
                [session.ctx for session in live], want_hidden=True
            )
        else:
            results = []
            for session in live:
                policy.set_episode(session.seed)
                results.append(policy.act(session.ctx, want_hidden=True))
        latency = (time.perf_counter() - start) * 1000.0 / len(live)
        choices: list[_Choice] = []
        for session, result in zip(live, results, strict=True):
            hidden = result.hidden if result.hidden is not None else np.zeros(policy.feature_dim)
            risk = _pre(gut, hidden)
            decision = session.controller.decide(risk)
            if decision.level != 0:
                raise RuntimeError(f"intervention {decision} fired in an un-intervened run")
            choices.append(
                _Choice(
                    action=result.action,
                    result=result,
                    decision=decision,
                    risk=risk,
                    n_candidates=1,
                    p_post=None,
                    post_feature=policy.embed_action(session.ctx, result.action),
                    latency_ms=latency,
                )
            )
        for session, choice in zip(live, choices, strict=True):
            _apply(session, choice, rollout)
        if callable(clear_cache):
            clear_cache()
        done = [session for session in live if session.done]
        live = [session for session in live if not session.done]
        for session in done:
            on_episode(_finish(session, rollout))
            finished += 1
        refill()
    return finished
