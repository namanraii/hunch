"""C0 data engine on a fake ALFWorld backend: gut off, sleep off, resume after a kill,
admissible commands kept out of prompts and logs. Runs without alfworld, torch or GPUs."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hunch.agent.prompts import TEMPLATE_HASH, render_prompt
from hunch.config import HunchConfig, load_config
from hunch.envs import alfworld_env
from hunch.envs.alfworld_env import TASK_TYPES, GameEntry
from hunch.orchestrator import c0
from hunch.orchestrator.cycle import run_cycles
from hunch.storage import read_json, read_jsonl
from hunch.textutil import hash_embed
from hunch.types import NOOP_OBSERVATION, ActResult, Context

ROOT = Path(__file__).resolve().parents[1]
SECRET = "go to secretplace 7"
FOLDERS = {
    "pick_and_place_simple-Apple-None-Fridge-1": "pick_and_place",
    "look_at_obj_in_light-Book-None-DeskLamp-2": "look_at_obj_in_light",
    "pick_heat_then_place_in_recep-Egg-None-Plate-3": "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep-Mug-None-Cabinet-4": "pick_cool_then_place_in_recep",
    "pick_clean_then_place_in_recep-Cup-None-Shelf-5": "pick_clean_then_place_in_recep",
    "pick_two_obj_and_place-Pen-None-Desk-6": "pick_two_obj_and_place",
}
TRIALS = {"train": 5, "valid_seen": 2, "valid_unseen": 2}


class FakeGame:
    def __init__(self, path: str) -> None:
        self.path = path
        self.room = "a"
        self.won = False

    def _state(self, feedback: str) -> dict[str, Any]:
        return {
            "feedback": feedback,
            "won": self.won,
            "facts": [f"at(agent, {self.room})", f"game({self.path})"],
            "admissible_commands": ["go to b", "go to a", "win", SECRET, "look"],
        }

    def reset(self) -> dict[str, Any]:
        self.room, self.won = "a", False
        return self._state(
            "-= Welcome to TextWorld, ALFRED! =-\n\nYou are in room a.\n\n"
            "Your task is to: put x in y."
        )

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
    class EnvInfos:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    @classmethod
    def start(cls, path: str, request_infos: Any, wrappers: list[Any]) -> FakeGame:
        return FakeGame(path)


class Killed(BaseException):
    """Stands in for SIGKILL / a dropped Kaggle session in the middle of a run."""


class StubBatchPolicy:
    """Deterministic stand-in for TransformersPolicy.act_batch. Records every prompt."""

    feature_dim = 16

    def __init__(self, kill_after_calls: int | None = None) -> None:
        self.prompts: list[str] = []
        self.calls = 0
        self.batch_sizes: list[int] = []
        self.kill_after_calls = kill_after_calls

    def set_episode(self, seed: int) -> None:
        del seed

    def _one(self, ctx: Context) -> ActResult:
        prompt = render_prompt(ctx)
        self.prompts.append(prompt)
        t = len(ctx.history)
        winner = int(ctx.game_id.split("trial_T")[1][0]) % 2 == 0
        if t == 0:
            action, ok = "noop", False  # a parse failure on step 0
        elif t == 1:
            action, ok = "go to b", True
        else:
            action, ok = ("win" if winner else "dance"), True
        return ActResult(
            thought="stub",
            action=action,
            hidden=hash_embed(prompt, self.feature_dim),
            tokens_in=len(prompt.split()),
            tokens_out=3,
            logprobs=[],
            parse_ok=ok,
            raw=f"Thought: stub\nAction: {action}" if ok else "no action here",
        )

    def act_batch(self, ctxs: list[Context], want_hidden: bool = True) -> list[ActResult]:
        self.calls += 1
        if self.kill_after_calls is not None and self.calls > self.kill_after_calls:
            raise Killed()
        self.batch_sizes.append(len(ctxs))
        return [self._one(ctx) for ctx in ctxs]

    def act(self, ctx: Context, want_hidden: bool = True) -> ActResult:
        return self.act_batch([ctx], want_hidden)[0]

    def sample(self, ctx: Context, n: int, temperature: float) -> list[ActResult]:
        raise AssertionError("C0 never resamples")

    def embed_action(self, ctx: Context, action: str) -> np.ndarray:
        return hash_embed(render_prompt(ctx) + "\n" + action, self.feature_dim)

    def reflect(self, ctx: Context, max_tokens: int) -> str:
        raise AssertionError("C0 never reflects")


def _make_data(root: Path) -> list[str]:
    ids = []
    for split, n in TRIALS.items():
        for folder in FOLDERS:
            for index in range(n):
                trial = root / "json_2.1.1" / split / folder / f"trial_T{index}000"
                trial.mkdir(parents=True)
                (trial / "game.tw-pddl").write_text(json.dumps({"solvable": True}))
                ids.append((trial / "game.tw-pddl").relative_to(root).as_posix())
    return ids


@pytest.fixture
def fake_alfworld(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data = tmp_path / "alfworld"
    _make_data(data)
    monkeypatch.setenv("ALFWORLD_DATA", str(data))
    monkeypatch.setattr(
        alfworld_env, "_load_backend", lambda: (FakeTextworld, lambda shuffle: None, object)
    )
    return data


def _config(tmp_path: Path, **env: Any) -> HunchConfig:
    holdout = {
        "warmstart_30": [
            f"json_2.1.1/train/{folder}/trial_T0000/game.tw-pddl" for folder in FOLDERS
        ]
    }
    path = tmp_path / "holdout.json"
    path.write_text(json.dumps(holdout))
    config = load_config(ROOT / "configs" / "c0_alfworld_smoke.yaml").model_copy(deep=True)
    config.model.backend = "scripted"  # never reached: build_policy is patched in these tests
    config.env.pool_size = TRIALS["train"] * len(FOLDERS)
    config.env.holdout = str(path)
    config.env.dev_games = 6
    config.env.max_steps = 6
    config.gut.feature_dim = StubBatchPolicy.feature_dim
    for key, value in env.items():
        setattr(config.env, key, value)
    return config


def _patch_policy(monkeypatch: pytest.MonkeyPatch, policy: StubBatchPolicy) -> None:
    monkeypatch.setattr(c0, "build_policy", lambda config, seed: (policy, "adapter_v0:test"))


def _text_files(run: Path) -> list[Path]:
    return [path for path in run.rglob("*") if path.is_file() and path.suffix != ".npz"]


def test_c0_configs_are_unintervened_and_log_6144() -> None:
    for name in ("c0_alfworld.yaml", "c0_alfworld_smoke.yaml"):
        config = load_config(ROOT / "configs" / name)
        c0.check_c0(config)
        assert config.env.kind == "alfworld" and config.model.backend == "transformers"
        assert config.wake.levels == [] and config.wake.k_start == 0
        assert config.sleep.enabled is False
        assert config.gut.layers == [14, 18, 22, 25]
        assert config.gut.feature_dim == 4 * 1536
        assert config.env.pool_size == 3553
        assert config.model.adapter_sha256 == (
            "8da1fa9f4a7e18b80e60ba32b2eac3155d9ccf62041ff187045be9b61ff4186a"
        )
    full = load_config(ROOT / "configs" / "c0_alfworld.yaml")
    assert full.env.day_episodes == 1500 and full.env.parallel == 8
    assert full.env.eval_splits == ["dev", "valid_seen", "valid_unseen"]


def test_check_c0_refuses_gut_and_sleep() -> None:
    base = load_config(ROOT / "configs" / "c0_alfworld.yaml")
    gut_on = base.model_copy(deep=True)
    gut_on.wake.levels = [1]
    sleep_on = base.model_copy(deep=True)
    sleep_on.sleep.enabled = True
    for config in (gut_on, sleep_on):
        with pytest.raises(ValueError):
            c0.check_c0(config)


def test_holdout_file_covers_the_warmstart_and_reserve_lists() -> None:
    holdout = c0.load_holdout(str(ROOT / "configs" / "c0_holdout.json"))
    assert len(set(holdout["warmstart_30"])) == 30
    assert len(set(holdout["easy_reserve_60"])) == 60
    assert set(holdout["warmstart_30"]) <= set(holdout["easy_reserve_60"])
    assert len(set(holdout["sft_expert_150"])) == 150
    for ids in holdout.values():
        assert all(game_id.endswith("/game.tw-pddl") for game_id in ids)


def test_stratified_order_is_balanced_at_every_prefix() -> None:
    entries = [
        GameEntry(f"g/{task_type}/{index}/game.tw-pddl", "train", task_type)
        for task_type in TASK_TYPES
        for index in range(40 if task_type != "look_at_obj_in_light" else 7)
    ]
    order = c0.stratified(entries, 60, random.Random(0))
    assert len(order) == len({entry.game_id for entry in order}) == 60
    first = order[:12]
    assert all(sum(e.task_type == t for e in first) == 2 for t in TASK_TYPES)
    counts = {t: sum(e.task_type == t for e in order) for t in TASK_TYPES}
    assert counts["look_at_obj_in_light"] == 7  # ran out, the others take up the slack
    assert order == c0.stratified(entries, 60, random.Random(0))


def test_c0_run_end_to_end_on_fake_alfworld(
    tmp_path: Path, fake_alfworld: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = StubBatchPolicy()
    _patch_policy(monkeypatch, policy)
    config = _config(tmp_path, eval_splits=["dev", "valid_seen", "valid_unseen"])
    run = tmp_path / "run"
    state = run_cycles(config, run, seed=0)
    assert state.next_cycle == 1 and state.probe_dir is None
    wake = run / "cycle_000" / "wake"
    episodes = read_jsonl(wake / "episodes.jsonl")
    steps = read_jsonl(wake / "steps.jsonl")
    assert len(episodes) == 8 and len({row["game_id"] for row in episodes}) == 8
    types = [row["task_type"] for row in episodes]
    assert set(types) == set(TASK_TYPES)  # 8 games cover all six types
    holdout = set(read_json(Path(config.env.holdout or ""))["warmstart_30"])
    dev = set(read_json(run / "cycle_000" / "eval" / "dev" / "plan.json")["games"])
    assert len(dev) == 6
    wake_ids = {row["game_id"] for row in episodes}
    assert not wake_ids & holdout and not wake_ids & dev and not dev & holdout
    assert all(row["adapter_id"] == "adapter_v0:test" for row in episodes)
    assert all(row["prompt_hash"] == TEMPLATE_HASH for row in steps)
    assert all(row["intervention_level"] == 0 for row in steps)
    assert sum(not row["parse_ok"] for row in steps) == 8  # step 0 of each game
    for row in episodes:
        with np.load(wake / "features" / f"{row['episode_id']}.npz") as shard:
            assert shard["pre"].shape == (row["n_steps"], 16)
            assert shard["pre"].dtype == np.float16
            assert shard["post"].shape == (row["n_steps"], 16)
    assert max(policy.batch_sizes) == 4  # batched at env.parallel
    metrics = read_json(wake / "metrics.json")
    assert metrics["overall"]["n_games"] == 8
    assert set(metrics["by_task_type"]) == set(TASK_TYPES)
    assert metrics["overall"]["parse_fail_rate"] > 0
    low, high = metrics["overall"]["success_ci"]
    assert low <= metrics["overall"]["success"] <= high
    for split, n in (("dev", 6), ("valid_seen", 12), ("valid_unseen", 12)):
        assert (
            read_json(run / "cycle_000" / "eval" / split / "metrics.json")["overall"]["n_games"]
            == n
        )
    done = read_json(run / "cycle_000" / "eval" / "DONE")
    assert set(done) >= {"dev", "valid_seen", "valid_unseen", "files"}
    assert not (run / "cycle_000" / "triage").exists()  # sleep off
    assert not list(run.rglob("probes*"))  # no probe fit


def test_admissible_commands_never_reach_prompts_or_logs(
    tmp_path: Path, fake_alfworld: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = StubBatchPolicy()
    _patch_policy(monkeypatch, policy)
    run = tmp_path / "run"
    run_cycles(_config(tmp_path, eval_splits=["dev"]), run, seed=0)
    assert policy.prompts
    assert not any(SECRET in prompt for prompt in policy.prompts)
    assert not any("secretplace" in prompt for prompt in policy.prompts)
    assert not any("admissible" in prompt.lower() for prompt in policy.prompts)
    for path in run.rglob("*"):
        if path.is_file():
            assert b"secretplace" not in path.read_bytes(), path


def test_kill_mid_run_resumes_without_duplicates(
    tmp_path: Path, fake_alfworld: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, eval_splits=[])
    reference = tmp_path / "reference"
    _patch_policy(monkeypatch, StubBatchPolicy())
    run_cycles(config, reference, seed=0)
    ref_rows = read_jsonl(reference / "cycle_000" / "wake" / "episodes.jsonl")

    run = tmp_path / "run"
    _patch_policy(monkeypatch, StubBatchPolicy(kill_after_calls=9))
    with pytest.raises(Killed):
        run_cycles(config, run, seed=0)
    wake = run / "cycle_000" / "wake"
    before = read_jsonl(wake / "episodes.jsonl")
    assert 0 < len(before) < 8
    assert not (wake / "DONE").exists() and (wake / "PARTIAL").exists()
    # Leave the debris a real SIGKILL can: orphan steps, a torn row, a half-written shard.
    with (wake / "steps.jsonl").open("a") as handle:
        handle.write(json.dumps({"episode_id": "ep_orphan", "t": 0}) + "\n")
    with (wake / "episodes.jsonl").open("a") as handle:
        handle.write('{"episode_id": "ep_torn", "game_')
    (wake / "features" / "ep_orphan.npz").write_bytes(b"partial")
    (wake / "features" / "ep_x.npz.tmp").write_bytes(b"partial")

    resumed = StubBatchPolicy()
    _patch_policy(monkeypatch, resumed)
    run_cycles(config, run, seed=0)
    after = read_jsonl(wake / "episodes.jsonl")
    steps = read_jsonl(wake / "steps.jsonl")
    assert len(after) == 8 and len({row["episode_id"] for row in after}) == 8
    assert after[: len(before)] == before  # committed episodes untouched
    assert sum(row["n_steps"] for row in after) == len(steps)
    assert {row["episode_id"] for row in steps} == {row["episode_id"] for row in after}
    shards = sorted(path.name for path in (wake / "features").iterdir())
    assert shards == sorted(f"{row['episode_id']}.npz" for row in after)
    assert sorted(row["game_id"] for row in after) == sorted(row["game_id"] for row in ref_rows)
    games_rerun = {ctx.split("Goal:")[0] for ctx in resumed.prompts}
    assert games_rerun  # the resumed process did work
    assert (wake / "DONE").exists() and not (wake / "PARTIAL").exists()
    run_cycles(config, run, seed=0)  # a finished run is a no-op
    assert len(read_jsonl(wake / "episodes.jsonl")) == 8


def test_mirror_restores_a_fresh_machine(
    tmp_path: Path, fake_alfworld: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, eval_splits=[])
    drive = tmp_path / "drive"
    first = tmp_path / "box1"
    _patch_policy(monkeypatch, StubBatchPolicy(kill_after_calls=9))
    with pytest.raises(Killed):
        run_cycles(config, first, seed=0, mirror=drive)
    # A kill skips the final sync; the mirror holds what the last sync copied.
    c0.Mirror(first, drive, 0).sync()
    mirrored = read_jsonl(drive / "cycle_000" / "wake" / "episodes.jsonl")
    assert mirrored
    (drive / "state.json").write_text((first / "state.json").read_text())
    second = tmp_path / "box2"  # new session, empty disk
    _patch_policy(monkeypatch, StubBatchPolicy())
    run_cycles(config, second, seed=0, mirror=drive)
    rows = read_jsonl(second / "cycle_000" / "wake" / "episodes.jsonl")
    assert len(rows) == 8 and rows[: len(mirrored)] == mirrored
    assert len(read_jsonl(drive / "cycle_000" / "wake" / "episodes.jsonl")) == 8
    assert (drive / "cycle_000" / "wake" / "DONE").exists()


def test_adapter_guard_checks_hash_and_frozen_template(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs" / "c0_alfworld.yaml").model_copy(deep=True)
    adapter = tmp_path / "adapter_v0"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    config.model.adapter = str(adapter)
    with pytest.raises(ValueError, match="sha256"):
        c0.resolve_adapter(config)
    digest = c0.sha256_file(adapter / "adapter_model.safetensors")
    config.model.adapter_sha256 = digest
    with pytest.raises(ValueError, match="FROZEN"):
        c0.resolve_adapter(config)
    frozen = {"adapter_sha256": digest, "template_hash": "0" * 64}
    (adapter / "FROZEN.json").write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="template"):
        c0.resolve_adapter(config)
    frozen["template_hash"] = "95b98f35ae201408f9316fa6361ed8b7652c816f2f4e9ca4d5d5af52bd1bbc38"
    (adapter / "FROZEN.json").write_text(json.dumps(frozen))
    assert c0.resolve_adapter(config) == (adapter, digest)


def test_real_adapter_v0_passes_the_guard_when_present() -> None:
    path = Path("/workspace/hunch-warmstart-watch/extracted/warmstart/adapter_v0")
    if not path.is_dir():
        pytest.skip("adapter v0 is not on this machine")
    config = load_config(ROOT / "configs" / "c0_alfworld.yaml").model_copy(deep=True)
    config.model.adapter = str(path)
    assert c0.resolve_adapter(config)[1] == config.model.adapter_sha256


def test_recover_reruns_an_episode_whose_mirror_copy_is_incomplete(tmp_path: Path) -> None:
    split = tmp_path / "wake"
    (split / "features").mkdir(parents=True)

    def row(episode_id: str, n_steps: int) -> dict[str, Any]:
        return {"episode_id": episode_id, "game_id": f"g_{episode_id}", "n_steps": n_steps}

    rows = [row("whole", 2), row("short_steps", 2), row("no_shard", 1)]
    (split / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    steps = [
        {"episode_id": "whole", "t": 0},
        {"episode_id": "whole", "t": 1},
        {"episode_id": "short_steps", "t": 0},
        {"episode_id": "no_shard", "t": 0},
    ]
    (split / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in steps))
    for name in ("whole", "short_steps"):
        np.savez(split / "features" / f"{name}.npz", pre=np.zeros((2, 4)), post=np.zeros((2, 4)))
    kept = c0.recover(split)
    assert [r["episode_id"] for r in kept] == ["whole"]
    assert [r["episode_id"] for r in read_jsonl(split / "steps.jsonl")] == ["whole", "whole"]
    assert [p.name for p in (split / "features").iterdir()] == ["whole.npz"]
