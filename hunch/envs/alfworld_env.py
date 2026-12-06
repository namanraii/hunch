"""ALFWorld text environment (TextWorld backend only, no THOR, no vision).

`alfworld` and `textworld` are imported lazily. Importing this module never needs them,
so the CPU checkout and Mac CI keep passing. Constructing `AlfworldEnv` without them
raises a clear error instead of falling back to the mock.

Hard rule: `admissible_commands` is read only to label an action invalid. It never
reaches `Obs.text`, a `StepResult`, the prompt, or any log the agent can read.
"""

from __future__ import annotations

import importlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hunch.textutil import sha256_text
from hunch.types import NOOP_OBSERVATION, Obs, StepResult

SPLITS = ("train", "valid_seen", "valid_unseen")
GAME_FILE = "game.tw-pddl"
TASK_TYPES = (
    "pick_and_place",
    "look_at_obj_in_light",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_clean_then_place_in_recep",
    "pick_two_obj_and_place",
)
# ALFRED folder prefixes that differ from the six names above.
_FOLDER_ALIASES = {"pick_and_place_simple": "pick_and_place"}
_TASK_MARKER = "Your task is to:"
_BANNER_RE = re.compile(r"^-= Welcome to TextWorld, ALFRED! =-\s*", re.MULTILINE)
_SPACES = re.compile(r"\s+")

MISSING_MESSAGE = (
    "ALFWorld is not installed. Install the text environment with `pip install alfworld` "
    "(no [full] extra), set ALFWORLD_DATA, and run `alfworld-download`. The CPU pipeline "
    "uses env.kind=mock and never needs this class."
)


class AlfworldUnavailable(RuntimeError):
    """Raised when alfworld/textworld cannot be imported."""


@dataclass(frozen=True)
class GameEntry:
    game_id: str
    split: str
    task_type: str


def data_root(root: str | os.PathLike[str] | None = None) -> Path:
    value = root if root is not None else os.environ.get("ALFWORLD_DATA")
    if not value:
        raise RuntimeError("ALFWORLD_DATA is not set and no data root was given")
    return Path(os.path.expandvars(str(value))).expanduser()


def task_type_from_folder(folder: str) -> str | None:
    """`pick_heat_then_place_in_recep-Apple-None-Microwave-1` -> `pick_heat_...`."""
    prefix = folder.split("-", 1)[0]
    name = _FOLDER_ALIASES.get(prefix, prefix)
    return name if name in TASK_TYPES else None


def _split_dirs(root: Path, split: str) -> list[Path]:
    """Split folders sit at `root/<split>` or one level down (`root/json_2.1.1/<split>`)."""
    found = [root / split] if (root / split).is_dir() else []
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / split).is_dir():
                found.append(child / split)
    return found


def _solvable(game_file: Path) -> bool:
    try:
        with game_file.open() as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return False
    return bool(data.get("solvable", False))


def build_catalog(
    root: str | os.PathLike[str] | None = None, check_solvable: bool = True
) -> list[GameEntry]:
    """Every playable game file under train / valid_seen / valid_unseen, sorted by id.

    The id is the game file path relative to the data root. Folders outside the six task
    types (for example `pick_and_place_with_movable_recep`, which ships no game file) and
    games ALFWorld marks unsolvable are skipped, matching ALFWorld's own loader.
    """
    base = data_root(root)
    entries: list[GameEntry] = []
    for split in SPLITS:
        for split_dir in _split_dirs(base, split):
            for game_file in sorted(split_dir.glob(f"*/*/{GAME_FILE}")):
                folder = game_file.parent.parent.name
                if "movable" in folder or "Sliced" in folder:
                    continue
                task_type = task_type_from_folder(folder)
                if task_type is None:
                    continue
                if check_solvable and not _solvable(game_file):
                    continue
                game_id = game_file.relative_to(base).as_posix()
                entries.append(GameEntry(game_id=game_id, split=split, task_type=task_type))
    entries.sort(key=lambda entry: entry.game_id)
    return entries


def catalog_counts(entries: list[GameEntry]) -> dict[str, Any]:
    by_split = Counter(entry.split for entry in entries)
    by_type: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        counts = Counter(entry.task_type for entry in entries if entry.split == split)
        by_type[split] = {name: counts.get(name, 0) for name in TASK_TYPES}
    return {
        "total": len(entries),
        "by_split": {split: by_split.get(split, 0) for split in SPLITS},
        "by_split_and_type": by_type,
    }


def split_feedback(feedback: str) -> tuple[str, str]:
    """Initial feedback -> (scene, task). Drops the TextWorld banner."""
    text = _BANNER_RE.sub("", feedback).strip()
    if _TASK_MARKER in text:
        scene, task = text.split(_TASK_MARKER, 1)
        return scene.strip(), task.strip().rstrip(".").strip()
    return text, ""


def normalize_action(action: str) -> str:
    return _SPACES.sub(" ", action.strip().lower())


def facts_hash(facts: Any) -> str:
    """Order-free hash of the TextWorld world facts. Two equal worlds hash the same."""
    return sha256_text("\n".join(sorted(str(fact) for fact in facts)))[:16]


def _load_backend() -> tuple[Any, Any, Any]:
    try:
        textworld = importlib.import_module("textworld")
        wrappers = importlib.import_module("alfworld.agents.environment.alfred_tw_env")
    except ImportError as exc:
        raise AlfworldUnavailable(MISSING_MESSAGE) from exc
    return textworld, wrappers.AlfredDemangler, wrappers.AlfredInfos


class AlfworldEnv:
    """One ALFWorld game at a time, loaded from its exact game file.

    This uses the same TextWorld wrappers that `AlfredTWEnv.init_env` registers
    (`AlfredDemangler(shuffle=False)`, `AlfredInfos`), but loads the requested game file
    directly instead of letting the gym cycle through the list, so `reset(game_id)` is
    exact and repeatable.

    `state_id` hashes the world facts, not the feedback text, so two different rooms with
    the same sentence still get different ids. An invalid action is never sent to the
    engine: it returns `NOOP_OBSERVATION`, `is_noop=True`, and the unchanged `state_id`.
    """

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self._textworld, self._demangler, self._infos = _load_backend()
        self.root = data_root(root)
        if not self.root.is_dir():
            raise RuntimeError(f"ALFWORLD_DATA {self.root} does not exist; run alfworld-download")
        self._env: Any = None
        self._game_id: str | None = None
        self._task = ""
        self._task_type = ""
        self._scene = ""
        self._state_id = ""
        self._admissible: frozenset[str] = frozenset()

    # -- engine -----------------------------------------------------------------------------
    def _open(self, game_file: Path) -> Any:
        if self._env is not None:
            self._env.close()
        request = self._textworld.EnvInfos(
            won=True, admissible_commands=True, facts=True, extras=["gamefile"]
        )
        return self._textworld.start(
            str(game_file),
            request_infos=request,
            wrappers=[self._demangler(shuffle=False), self._infos],
        )

    def _absorb(self, state: Any) -> None:
        self._state_id = facts_hash(state["facts"])
        self._admissible = frozenset(
            normalize_action(command) for command in state["admissible_commands"]
        )

    # -- Env protocol ----------------------------------------------------------------------
    def reset(self, game_id: str) -> Obs:
        game_file = self.root / game_id
        if not game_file.is_file():
            raise FileNotFoundError(f"no game file {game_file}")
        folder = game_file.parent.parent.name
        task_type = task_type_from_folder(folder)
        if task_type is None:
            raise ValueError(f"cannot read a task type from {folder!r}")
        self._env = self._open(game_file)
        state = self._env.reset()
        scene, task = split_feedback(state["feedback"])
        self._game_id = game_id
        self._task = task
        self._task_type = task_type
        self._scene = scene
        self._absorb(state)
        return self._obs()

    def step(self, action: str) -> StepResult:
        if self._env is None:
            raise RuntimeError("reset the environment before stepping")
        command = normalize_action(action)
        if command not in self._admissible:
            return StepResult(
                observation=NOOP_OBSERVATION,
                reward=0.0,
                done=False,
                is_noop=True,
                success=False,
                state_id=self._state_id,
            )
        state, _score, _done = self._env.step(command)
        self._absorb(state)
        observation = str(state["feedback"]).strip()
        if observation != NOOP_OBSERVATION:
            self._scene = observation
        success = bool(state["won"])
        return StepResult(
            observation=observation,
            reward=1.0 if success else 0.0,
            done=success,
            is_noop=observation == NOOP_OBSERVATION,
            success=success,
            state_id=self._state_id,
        )

    def replay(self, game_id: str, actions: list[str]) -> Obs:
        """Fresh engine, same game, same prefix. Returns the last real scene, never a noop."""
        self.reset(game_id)
        for action in actions:
            self.step(action)
        return self._obs()

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    def _obs(self) -> Obs:
        if self._game_id is None:
            raise RuntimeError("reset the environment before reading it")
        return Obs(
            text=self._scene,
            task=self._task,
            game_id=self._game_id,
            task_type=self._task_type,
            state_id=self._state_id,
        )
