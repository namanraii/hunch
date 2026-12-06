"""The mock heuristic solves every task type when the failure coin is off."""

from __future__ import annotations

from hunch.agent.heuristic import HeuristicPolicy, parse_obs
from hunch.envs.household import TASK_TYPES, make_spec
from hunch.envs.mock_env import MockEnv, initial_world, render
from hunch.types import Context


def _rollout(game_id: str) -> tuple[bool, list[str]]:
    env = MockEnv()
    policy = HeuristicPolicy(failure_prob=0.0, seed=0)
    policy.set_episode(0)
    obs = env.reset(game_id)
    ctx = Context(
        task=obs.task,
        task_type=obs.task_type,
        window=8,
        observation=obs.text,
        initial_observation=obs.text,
        game_id=game_id,
    )
    trace: list[str] = [f"goal={obs.task}", obs.text]
    for _ in range(40):
        action = policy.act(ctx).action
        result = env.step(action)
        trace.append(f"{action} -> {result.observation}")
        ctx.append(action, result.observation)
        if result.success:
            return True, trace
    return False, trace


def test_solves_each_task_type() -> None:
    seen: set[str] = set()
    for index in range(80):
        game_id = f"train-{index:04d}"
        spec = make_spec(game_id)
        ok, trace = _rollout(game_id)
        rendered = "\n".join(trace)
        assert ok, rendered
        assert "Nothing happens." not in rendered
        seen.add(spec.task_type)
    assert seen == set(TASK_TYPES)


def test_observation_roundtrip() -> None:
    for index in range(20):
        spec = make_spec(f"train-{index:04d}")
        world = initial_world(spec)
        view = parse_obs(render(world))
        assert view.location == world.location
        assert view.holding is None
