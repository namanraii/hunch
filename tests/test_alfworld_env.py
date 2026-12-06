"""ALFWorld wrapper against a fake TextWorld backend. Runs without alfworld installed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from hunch.envs import alfworld_env
from hunch.envs.alfworld_env import (
    TASK_TYPES,
    AlfworldEnv,
    AlfworldUnavailable,
    build_catalog,
    catalog_counts,
    split_feedback,
    task_type_from_folder,
)
from hunch.types import NOOP_OBSERVATION

SECRET = "go to secretplace 1"
BANNER = "-= Welcome to TextWorld, ALFRED! =-\n\n"
FOLDERS = {
    "pick_and_place_simple-Apple-None-Fridge-1": "pick_and_place",
    "look_at_obj_in_light-Book-None-DeskLamp-2": "look_at_obj_in_light",
    "pick_heat_then_place_in_recep-Egg-None-Plate-3": "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep-Mug-None-Cabinet-4": "pick_cool_then_place_in_recep",
    "pick_clean_then_place_in_recep-Cup-None-Shelf-5": "pick_clean_then_place_in_recep",
    "pick_two_obj_and_place-Pen-None-Desk-6": "pick_two_obj_and_place",
}


def _make_data(root: Path) -> None:
    for split in ("train", "valid_seen", "valid_unseen", "valid_train"):
        for folder in FOLDERS:
            trial = root / "json_2.1.1" / split / folder / "trial_T1"
            trial.mkdir(parents=True)
            (trial / "game.tw-pddl").write_text(json.dumps({"solvable": True}))
    unsolvable = root / "json_2.1.1" / "train" / "pick_two_obj_and_place-X-None-Y-9" / "trial_T2"
    unsolvable.mkdir(parents=True)
    (unsolvable / "game.tw-pddl").write_text(json.dumps({"solvable": False}))
    movable = root / "json_2.1.1" / "train" / "pick_and_place_with_movable_recep-A-B-C-1" / "t"
    movable.mkdir(parents=True)
    (movable / "game.tw-pddl").write_text(json.dumps({"solvable": True}))


class FakeGame:
    """Two rooms. `go to b` moves, `win` wins. Admissible list includes a secret command."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.room = "a"
        self.won = False

    def _state(self, feedback: str) -> dict[str, Any]:
        return {
            "feedback": feedback,
            "won": self.won,
            "facts": [f"at(agent, {self.room})", f"game({Path(self.path).parent.name})"],
            "admissible_commands": ["go to b", "go to a", "win", SECRET, "look"],
        }

    def reset(self) -> dict[str, Any]:
        self.room, self.won = "a", False
        return self._state(BANNER + "You are in room a.\n\nYour task is to: put x in y.")

    def step(self, command: str) -> tuple[dict[str, Any], float, bool]:
        if command.startswith("go to "):
            self.room = command[-1]
            return self._state(f"You arrive at {self.room}."), 0.0, False
        if command == "win":
            self.won = True
            return self._state("You win."), 1.0, True
        return self._state(NOOP_OBSERVATION), 0.0, False

    def close(self) -> None:
        pass


class FakeTextworld:
    started: list[str] = []

    class EnvInfos:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    @classmethod
    def start(cls, path: str, request_infos: Any, wrappers: list[Any]) -> FakeGame:
        cls.started.append(path)
        return FakeGame(path)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AlfworldEnv:
    _make_data(tmp_path)
    monkeypatch.setenv("ALFWORLD_DATA", str(tmp_path))
    monkeypatch.setattr(
        alfworld_env, "_load_backend", lambda: (FakeTextworld, lambda shuffle: None, object)
    )
    return AlfworldEnv()


def test_missing_alfworld_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(name: str) -> Any:
        raise ImportError(name)

    monkeypatch.setattr(alfworld_env.importlib, "import_module", boom)
    with pytest.raises(AlfworldUnavailable, match="pip install alfworld"):
        AlfworldEnv()


def test_task_types_from_folder() -> None:
    for folder, name in FOLDERS.items():
        assert task_type_from_folder(folder) == name
    assert task_type_from_folder("pick_and_place_with_movable_recep-A-B-C-1") is None
    assert len(TASK_TYPES) == 6


def test_catalog_counts_and_ids(tmp_path: Path) -> None:
    _make_data(tmp_path)
    entries = build_catalog(tmp_path)
    counts = catalog_counts(entries)
    assert counts["by_split"] == {"train": 6, "valid_seen": 6, "valid_unseen": 6}
    assert all(v == 1 for v in counts["by_split_and_type"]["train"].values())
    first = entries[0]
    assert first.game_id.startswith("json_2.1.1/")
    assert first.game_id.endswith("game.tw-pddl")
    assert (tmp_path / first.game_id).is_file()
    assert entries == build_catalog(tmp_path)


def test_split_feedback() -> None:
    scene, task = split_feedback(BANNER + "You are in room a.\n\nYour task is to: put x in y.")
    assert scene == "You are in room a."
    assert task == "put x in y"


def test_reset_step_and_noop(env: AlfworldEnv) -> None:
    game = build_catalog()[0]
    obs = env.reset(game.game_id)
    assert obs.text == "You are in room a."
    assert obs.task == "put x in y"
    assert obs.task_type == game.task_type
    assert FakeTextworld.started[-1].endswith(game.game_id)
    bad = env.step("dance")
    assert bad.observation == NOOP_OBSERVATION
    assert bad.is_noop and not bad.success and bad.state_id == obs.state_id
    moved = env.step("Go to  B")
    assert not moved.is_noop and moved.state_id != obs.state_id
    won = env.step("win")
    assert won.success and won.done and won.reward == 1.0


def test_admissible_commands_never_leak(env: AlfworldEnv) -> None:
    game = build_catalog()[0]
    seen = [repr(env.reset(game.game_id))]
    for action in ["dance", "go to b", "look", "nope", "win"]:
        seen.append(repr(env.step(action)))
    seen.append(repr(env.replay(game.game_id, ["go to b", "dance"])))
    assert not any(SECRET in text for text in seen)


def test_replay_matches_live(env: AlfworldEnv) -> None:
    game = build_catalog()[0]
    env.reset(game.game_id)
    actions = ["dance", "go to b", "zzz", "go to a", "go to b"]
    live = [env.step(action) for action in actions]
    fresh = AlfworldEnv()
    for length in range(1, len(actions) + 1):
        obs = fresh.replay(game.game_id, actions[:length])
        assert obs.state_id == live[length - 1].state_id
        assert obs.text != NOOP_OBSERVATION
    assert fresh.replay(game.game_id, ["dance"]).text == "You are in room a."
