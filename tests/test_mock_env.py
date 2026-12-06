"""Replay determinism and the no-op contract for the mock household."""

from __future__ import annotations

import random

from hunch.envs.mock_env import MockEnv
from hunch.types import NOOP_OBSERVATION


def test_noop_leaves_state_unchanged() -> None:
    env = MockEnv()
    obs = env.reset("train-0000")
    result = env.step("dance")
    assert result.is_noop
    assert result.observation == NOOP_OBSERVATION
    assert result.state_id == obs.state_id
    assert result.success is False


def test_replay_matches_live_steps_on_100_games() -> None:
    vocab = [
        "dance",
        "go to fridge 1",
        "go to countertop 1",
        "go to microwave 1",
        "go to sinkbasin 1",
        "open fridge 1",
        "open microwave 1",
        "take apple 1 from countertop 1",
        "take mug 1 from fridge 1",
        "examine apple 1",
        "put apple 1 in/on diningtable 1",
    ]
    rng = random.Random(0)
    for index in range(100):
        game_id = f"train-{index:04d}"
        actions = [rng.choice(vocab) for _ in range(8)]
        live = MockEnv()
        first = live.reset(game_id)
        state_ids = [first.state_id]
        texts = [first.text]
        noops = [False]
        for action in actions:
            result = live.step(action)
            state_ids.append(result.state_id)
            texts.append(result.observation)
            noops.append(result.is_noop)
            if result.is_noop:
                assert result.state_id == state_ids[-2]
        replay = MockEnv()
        for length in range(len(actions) + 1):
            got = replay.replay(game_id, actions[:length])
            assert got.state_id == state_ids[length]
            assert got.task == first.task
            assert got.game_id == game_id
            # A no-op's step message is "Nothing happens." Replay returns the scene,
            # which is what dreaming continues from. The scene matches on real actions.
            if not noops[length]:
                assert got.text == texts[length]
        again = MockEnv().replay(game_id, actions)
        assert again.state_id == state_ids[-1]
        assert again.text == replay.replay(game_id, actions).text


def test_observation_does_not_list_commands() -> None:
    env = MockEnv()
    obs = env.reset("train-0003")
    assert "admissible" not in obs.text.lower()
    assert "Action:" not in obs.text


def test_success_stops_and_reward_is_one() -> None:
    env = MockEnv()
    obs = env.reset("train-0004")
    assert obs.task_type == "examine"
    result = (
        env.step("examine apple 1")
        if "apple" in obs.task
        else env.step("examine " + obs.task.removeprefix("look at "))
    )
    assert result.success
    assert result.done
    assert result.reward == 1.0
