import pytest
from hunch.agent.heuristic import HeuristicPolicy
from hunch.config import WakeCfg
from hunch.envs.mock_env import MockEnv
from hunch.gut.serve import ColdGut
from hunch.sleep.dataset import build_dataset
from hunch.sleep.dream import Dream, dream_replays
from hunch.sleep.gate import judge
from hunch.sleep.train import train_adapter
from hunch.sleep.triage import TriageEpisode, select_replay
from hunch.types import Risk
from hunch.wake.runner import RolloutConfig, run_batch


def test_triage_is_deterministic_and_respects_the_task_cap() -> None:
    episodes = []
    for index in range(40):
        task = "heat" if index % 2 == 0 else "clean"
        episodes.append(
            TriageEpisode(
                episode_id=f"ep{index:02d}",
                game_id=f"g{index}",
                task_type=task,
                success=index % 4 != 0,
                max_p_fail=0.1 if index % 3 else 0.9,
                intervened=index % 5 == 0,
            )
        )
    kwargs = dict(
        replay_frac=0.5,
        quotas={"blind": 0.35, "caught": 0.25, "saves": 0.20, "clean": 0.20},
        task_cap=0.4,
        false_alarm_tau=0.45,
    )
    first = select_replay(episodes, seed=1, **kwargs)
    second = select_replay(episodes, seed=1, **kwargs)
    third = select_replay(episodes, seed=2, **kwargs)
    assert first.ordered_ids == second.ordered_ids
    assert first.ordered_ids != third.ordered_ids
    budget = 20
    limit = max(1, int(0.4 * budget))
    for task in ("heat", "clean"):
        count = sum(
            1
            for episode in episodes
            if episode.episode_id in first.ordered_ids and episode.task_type == task
        )
        assert count <= limit
    assert set(first.false_alarm_ids).isdisjoint(first.ordered_ids)


def test_verified_dreams_drop_the_hindsight_hint() -> None:
    rollout = RolloutConfig(
        max_steps=20,
        loop_window=5,
        wake=WakeCfg(levels=[]),
        feature_dim=32,
        condition="mini",
        cycle=0,
        adapter_id=None,
        probe_id=None,
        skill_version=0,
        token_cap=400,
        split="train",
    )
    failed = run_batch(
        ["train-0020"],
        policy=HeuristicPolicy(1.0, seed=0),
        gut=ColdGut(),
        skills=None,
        rollout=rollout,
        base_seed=0,
        parallel=1,
    )
    assert failed[0].success is False
    dreams = dream_replays(
        failed,
        env=MockEnv(),
        policy=HeuristicPolicy(0.0, seed=0),
        skills=None,
        modes=["plain", "hint"],
        per_pivot=2,
        max_pivots=2,
        max_continuations=8,
        max_verified=4,
        max_steps=30,
        tau=0.45,
        token_cap=400,
        seed=0,
    )
    assert dreams
    assert any(dream.verified for dream in dreams)
    assert all("did not work" not in dream.prompt for dream in dreams)
    rows = build_dataset(failed, dreams, [], rehearsal_frac=0.0, seed=0)
    assert rows
    assert all(row["verified"] is True for row in rows)
    leaked = Dream(
        dream_id="bad",
        source_episode="ep",
        game_id="g",
        task_type="heat",
        task="heat apple 1 and put it in/on diningtable 1",
        pivot=0,
        mode="hint",
        verified=True,
        prefix=[],
        continuation=["dance"],
        prompt="Note: at this point the action dance did not work.",
        thought="x",
        action="dance",
    )
    with pytest.raises(ValueError):
        build_dataset([], [leaked], [], rehearsal_frac=0.0, seed=0)


def test_trainer_refuses_unverified_rows_and_faults_fail() -> None:
    with pytest.raises(ValueError):
        train_adapter(
            [{"verified": False}],
            parent_id=None,
            parent_failure_prob=0.0,
            cycle=0,
            config={},
            fault_inject=False,
            half_lr=False,
            improvement_step=0.05,
        )
    bad = train_adapter(
        [{"verified": True}],
        parent_id=None,
        parent_failure_prob=0.0,
        cycle=0,
        config={},
        fault_inject=True,
        half_lr=True,
        improvement_step=0.05,
    )
    assert bad["failure_prob"] == 1.0
    decision = judge(1.0, 0.0, 0.0, 1.0, max_drop_pts=5, retries=1)
    assert decision.accepted is False
    assert decision.retries == 1


def test_lockstep_drops_early_finishers() -> None:
    rollout = RolloutConfig(
        max_steps=40,
        loop_window=5,
        wake=WakeCfg(levels=[]),
        feature_dim=32,
        condition="mini",
        cycle=0,
        adapter_id=None,
        probe_id=None,
        skill_version=0,
        token_cap=400,
        split="train",
    )
    batches: list[list[str]] = []
    logs = run_batch(
        ["train-0004", "train-0005"],
        policy=HeuristicPolicy(0.0, seed=0),
        gut=ColdGut(),
        skills=None,
        rollout=rollout,
        base_seed=0,
        parallel=2,
        on_batch=batches.append,
    )
    by_game = {episode.game_id: episode for episode in logs}
    assert by_game["train-0004"].n_steps < by_game["train-0005"].n_steps
    assert len(batches[0]) == 2
    assert any(len(batch) == 1 for batch in batches)


def test_hot_gut_intervenes() -> None:
    class Hot:
        def pre(self, hidden: object) -> Risk:
            del hidden
            return Risk(0.95, 0.95, 0.1)

        def post(self, feats: object) -> float:
            del feats
            return 0.99

    rollout = RolloutConfig(
        max_steps=5,
        loop_window=5,
        wake=WakeCfg(
            levels=[1, 2, 3],
            budget_per_episode=6,
            cooldown=0,
            tau_on={"l1": 0.45, "l2": 0.60, "l3": 0.70},
            tau_off={"l1": 0.35, "l2": 0.50, "l3": 0.55},
            escalate_l2=True,
        ),
        feature_dim=32,
        condition="mini",
        cycle=0,
        adapter_id=None,
        probe_id=None,
        skill_version=0,
        token_cap=400,
        split="train",
    )
    logs = run_batch(
        ["train-0004"],
        policy=HeuristicPolicy(0.0, seed=0),
        gut=Hot(),
        skills=None,
        rollout=rollout,
        base_seed=0,
        parallel=1,
    )
    assert any(step.intervention_level > 0 for step in logs[0].steps)
