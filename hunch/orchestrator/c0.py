"""C0 data engine: un-intervened ALFWorld rollouts with frozen adapter v0.

Gut off (wake.levels: [], no probe loaded), sleep off. Hidden states are logged from the
policy's own generate call (Qwen2.5-1.5B: layers 14, 18, 22, 25 -> 6,144 values, fp16 on disk).

Every finished episode is committed on its own, in this order: its feature shard (atomic
.npz), its step rows, then its episode row. The episode row is the commit point. A kill
loses only the games in flight; the next launch drops orphan steps and shards, skips the
committed games, and continues with the rest of the fixed plan.

alfworld, torch and transformers are imported lazily, so this module imports on the Mac CI
with none of them installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from hunch.agent.prompts import RENDER_EQUIVALENT_HASHES, render_prompt
from hunch.config import HunchConfig
from hunch.envs.alfworld_env import TASK_TYPES, AlfworldEnv, GameEntry, build_catalog
from hunch.envs.household import stable_seed
from hunch.eval.stats import bootstrap_mean_ci, bootstrap_ratio_ci
from hunch.gut.serve import ColdGut
from hunch.records import EpisodeLog, episode_record, step_record
from hunch.storage import read_json, write_json
from hunch.textutil import hash_embed
from hunch.types import ActResult, Context, Env, Policy
from hunch.wake.runner import RolloutConfig, run_stream

EVAL_SPLITS = ("dev", "valid_seen", "valid_unseen")
DEV_SEED_TEXT = "c0:dev-slice"  # the dev slice does not move with the run seed
_MARKERS = ("episodes.jsonl", "DONE", "state.json")  # mirrored last


# ------------------------------------------------------------------------------ guards
def check_c0(config: HunchConfig) -> None:
    """Refuse anything that would make this run intervened or trained."""
    if config.env.kind != "alfworld":
        raise ValueError("the C0 engine runs env.kind=alfworld only")
    if config.wake.levels:
        raise ValueError(f"C0 is un-intervened: wake.levels must be [], got {config.wake.levels}")
    if config.wake.k_start or config.wake.k_nudge:
        raise ValueError("C0 injects no skills: wake.k_start and wake.k_nudge must be 0")
    if config.sleep.enabled:
        raise ValueError("C0 runs no sleep cycle: sleep.enabled must be false")
    if config.model.backend not in {"transformers", "scripted"}:
        raise ValueError(
            f"C0 backend must be transformers (adapter v0) or scripted (CPU dry run), "
            f"got {config.model.backend}"
        )
    for split in config.env.eval_splits:
        if split not in EVAL_SPLITS:
            raise ValueError(f"eval split {split!r} is not one of {EVAL_SPLITS}")


# ------------------------------------------------------------------------------ games
def _expand(value: str) -> Path:
    return Path(os.path.expandvars(value)).expanduser()


def load_catalog(config: HunchConfig, run_dir: Path) -> list[GameEntry]:
    """The real catalog (game.tw-pddl paths). Cached in the run so a resume sees the same."""
    cache = run_dir / "catalog.json"
    if cache.exists():
        rows = read_json(cache)
    elif config.env.catalog:
        rows = read_json(_expand(config.env.catalog))
    else:
        rows = [asdict(entry) for entry in build_catalog(config.env.data_root)]
    entries = [GameEntry(**row) for row in rows]
    n_train = sum(1 for entry in entries if entry.split == "train")
    if n_train != config.env.pool_size:
        raise ValueError(
            f"catalog has {n_train} train games but env.pool_size is {config.env.pool_size}"
        )
    if not cache.exists():
        write_json(cache, [asdict(entry) for entry in entries])
    return entries


def load_holdout(path: str | None) -> dict[str, list[str]]:
    if not path:
        return {}
    data = read_json(_expand(path))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold an object of game-id lists")
    return {
        str(key): [str(item) for item in value]
        for key, value in data.items()
        if isinstance(value, list)
    }


def stratified(entries: list[GameEntry], n: int, rng: random.Random) -> list[GameEntry]:
    """Round-robin over the six task types, each shuffled: equal counts, and every prefix of
    the order is balanced too (a run stopped early is still stratified). A type that runs
    out drops from the rotation."""
    pools: dict[str, list[GameEntry]] = {}
    for task_type in TASK_TYPES:
        games = sorted(
            (entry for entry in entries if entry.task_type == task_type),
            key=lambda entry: entry.game_id,
        )
        rng.shuffle(games)
        pools[task_type] = games
    picked: list[GameEntry] = []
    while len(picked) < n and any(pools.values()):
        for task_type in TASK_TYPES:
            if len(picked) >= n:
                break
            if pools[task_type]:
                picked.append(pools[task_type].pop())
    return picked


def c0_splits(
    catalog: list[GameEntry], holdout: dict[str, list[str]], dev_games: int
) -> dict[str, list[GameEntry]]:
    """dev: stratified train slice (fixed seed). train: what is left. Holdout ids are in
    neither. valid_seen / valid_unseen: the whole ALFWorld split."""
    held = {game_id for ids in holdout.values() for game_id in ids}
    known = {entry.game_id for entry in catalog}
    missing = sorted(held - known)
    if missing:
        raise ValueError(f"{len(missing)} holdout ids are not in the catalog, e.g. {missing[0]}")
    usable = sorted(
        (entry for entry in catalog if entry.split == "train" and entry.game_id not in held),
        key=lambda entry: entry.game_id,
    )
    dev = stratified(usable, dev_games, random.Random(stable_seed(DEV_SEED_TEXT)))
    dev_ids = {entry.game_id for entry in dev}
    return {
        "dev": dev,
        "train": [entry for entry in usable if entry.game_id not in dev_ids],
        "valid_seen": [entry for entry in catalog if entry.split == "valid_seen"],
        "valid_unseen": [entry for entry in catalog if entry.split == "valid_unseen"],
    }


# ------------------------------------------------------------------------------ policy
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_adapter(config: HunchConfig) -> tuple[Path, str]:
    """Frozen adapter directory and its weight hash. Refuses an unpinned or edited adapter."""
    if not config.model.adapter:
        raise ValueError("backend transformers needs model.adapter (the frozen adapter v0 dir)")
    adapter = _expand(config.model.adapter)
    weights = adapter / "adapter_model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"no adapter weights at {weights} (model.adapter={adapter})")
    digest = sha256_file(weights)
    if config.model.adapter_sha256 and digest != config.model.adapter_sha256:
        raise ValueError(f"adapter sha256 {digest} != pinned {config.model.adapter_sha256}")
    frozen = adapter / "FROZEN.json"
    if not frozen.is_file():
        raise ValueError(f"{adapter} has no FROZEN.json; only a frozen adapter may collect C0")
    meta = read_json(frozen)
    if meta.get("adapter_sha256") not in (None, digest):
        raise ValueError("FROZEN.json adapter_sha256 does not match the weights")
    if meta.get("template_hash") not in RENDER_EQUIVALENT_HASHES:
        raise ValueError(
            f"adapter was trained on template {meta.get('template_hash')}, which does not "
            "render the current prompt"
        )
    return adapter, digest


_SEEN = re.compile(r"you see (?P<items>.+?)\.(?:\s|$)", re.IGNORECASE)


class ScriptedPolicy:
    """CPU dry run of the C0 path on real ALFWorld (no model). Not a baseline.

    Visits the places named in the first scene in order, with a few made-up commands mixed in
    so no-ops happen. It reads only the prompt text, never the admissible commands. Features
    are hash embeddings of the prompt, at the configured width.
    """

    def __init__(self, feature_dim: int) -> None:
        self.feature_dim = feature_dim

    def set_episode(self, seed: int) -> None:
        del seed

    def _action(self, ctx: Context) -> str:
        match = _SEEN.search(ctx.initial_observation)
        places = []
        if match:
            places = [
                part.strip().removeprefix("a ").removeprefix("an ").strip()
                for part in re.split(r",| and ", match.group("items"))
            ]
            places = [place for place in places if place]
        t = len(ctx.history)
        if t % 4 == 3 or not places:
            return "dance"
        return f"go to {places[t % len(places)]}"

    def act_batch(self, ctxs: list[Context], want_hidden: bool = True) -> list[ActResult]:
        results = []
        for ctx in ctxs:
            prompt = render_prompt(ctx)
            action = self._action(ctx)
            results.append(
                ActResult(
                    thought="scripted",
                    action=action,
                    hidden=hash_embed(prompt, self.feature_dim) if want_hidden else None,
                    tokens_in=len(prompt.split()),
                    tokens_out=len(action.split()) + 2,
                    logprobs=[],
                    raw=f"Thought: scripted\nAction: {action}",
                )
            )
        return results

    def act(self, ctx: Context, want_hidden: bool = True) -> ActResult:
        return self.act_batch([ctx], want_hidden)[0]

    def sample(self, ctx: Context, n: int, temperature: float) -> list[ActResult]:
        return [self.act(ctx) for _ in range(n)]

    def embed_action(self, ctx: Context, action: str) -> np.ndarray:
        return hash_embed(render_prompt(ctx) + "\n" + action, self.feature_dim)

    def reflect(self, ctx: Context, max_tokens: int) -> str:
        return ""


def build_policy(config: HunchConfig, seed: int) -> tuple[Policy, str]:
    """(policy, adapter_id). The one load path: load_adapter_model on the frozen dir."""
    if config.model.backend == "scripted":
        return ScriptedPolicy(config.gut.feature_dim), "scripted"
    from hunch.agent.heuristic import TransformersPolicy, load_adapter_model

    adapter, digest = resolve_adapter(config)
    model, tokenizer = load_adapter_model(
        config.model.name,
        str(adapter),
        quantize=config.model.quant == "nf4",
        dtype=config.model.dtype,
    )
    policy = TransformersPolicy(
        config.model.name,
        model=model,
        tokenizer=tokenizer,
        layers=config.gut.layers,
        max_new_tokens=config.model.max_new_tokens,
        temperature=config.model.temperature,
        greedy=False,
        seed=seed,
    )
    if policy.feature_dim != config.gut.feature_dim:
        raise ValueError(
            f"policy features are {policy.feature_dim} wide; gut.feature_dim is "
            f"{config.gut.feature_dim}"
        )
    return policy, f"adapter_v0:{digest[:12]}"


def env_factory(config: HunchConfig) -> Callable[[], Env]:
    root = config.env.data_root

    def make() -> Env:
        return AlfworldEnv(root)

    return make


# ------------------------------------------------------------------------------ mirror
class Mirror:
    """Copies the run directory to a second place (for example a mounted Google Drive).

    Changed files are copied through a temp name and renamed. Commit files (episode rows,
    DONE markers, state.json) go last, so a copy cut short never shows an episode whose
    steps or features are missing. Stale PARTIAL markers and orphan feature shards are
    removed from the mirror; nothing else there is ever deleted.
    """

    def __init__(self, src: Path, dst: Path | None, every_min: float) -> None:
        self.src = src
        self.dst = dst
        self.every = every_min * 60.0
        self.last = time.monotonic()
        self._copied: dict[Path, tuple[int, int]] = {}

    def restore(self) -> int:
        """Fresh machine: pull the mirror into an empty run directory. Returns files copied."""
        if self.dst is None or not (self.dst / "state.json").exists():
            return 0
        if (self.src / "state.json").exists():
            return 0
        return _copy_tree(self.dst, self.src, {})

    def maybe_sync(self) -> None:
        if self.dst is not None and time.monotonic() - self.last >= self.every:
            self.sync()

    def sync(self) -> int:
        if self.dst is None:
            return 0
        copied = _copy_tree(self.src, self.dst, self._copied)
        for path in sorted(self.dst.rglob("*")):
            prunable = path.name == "PARTIAL" or path.parent.name == "features"
            if path.is_file() and prunable and not (self.src / path.relative_to(self.dst)).exists():
                path.unlink()
        self.last = time.monotonic()
        return copied


def _copy_tree(src: Path, dst: Path, copied: dict[Path, tuple[int, int]]) -> int:
    """Copy new or changed files. `copied` remembers (size, mtime_ns) of what this process
    copied; without an entry a file is skipped when the target has the same size and a
    mtime no older to the second (Drive keeps whole seconds)."""
    files = [path for path in sorted(src.rglob("*")) if path.is_file()]
    files = [path for path in files if not path.name.endswith(".tmp")]
    ordered = [path for path in files if path.name not in _MARKERS]
    ordered += [path for path in files if path.name in _MARKERS]
    count = 0
    for path in ordered:
        target = dst / path.relative_to(src)
        stat = path.stat()
        key = (stat.st_size, stat.st_mtime_ns)
        if path in copied:
            if copied[path] == key and target.exists():
                continue
        elif target.exists():
            other = target.stat()
            if other.st_size == stat.st_size and int(other.st_mtime) >= int(stat.st_mtime):
                copied[path] = key
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        shutil.copy2(path, temporary)
        os.replace(temporary, target)
        copied[path] = key
        count += 1
    return count


# ------------------------------------------------------------------------------ storage
def _read_lines(path: Path) -> list[dict[str, Any]]:
    """JSONL rows. A torn line (a kill mid-write) is dropped."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _rewrite(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    temporary.write_text(text)
    os.replace(temporary, path)


def _append(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("a") as handle:
        handle.write("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        handle.flush()
        os.fsync(handle.fileno())


def recover(split_dir: Path) -> list[dict[str, Any]]:
    """Committed episode rows. Drops torn lines, orphan steps, and orphan feature shards.

    An episode row whose step rows or feature shard are missing or short (only a mirror
    copied piecemeal can look like that; a local run commits the row last) is treated as not
    committed: its leftovers are dropped and the game runs again.
    """
    split_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = split_dir / "episodes.jsonl"
    steps_path = split_dir / "steps.jsonl"
    features = split_dir / "features"
    for stale in split_dir.rglob("*.tmp"):
        stale.unlink()
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for row in _read_lines(episodes_path):
        if row["episode_id"] not in seen:
            seen.add(row["episode_id"])
            rows.append(row)
    per_episode: dict[str, int] = {}
    all_steps = _read_lines(steps_path)
    for step in all_steps:
        per_episode[step["episode_id"]] = per_episode.get(step["episode_id"], 0) + 1
    episodes: list[dict[str, Any]] = []
    for row in rows:
        episode_id = str(row["episode_id"])
        n_steps = int(row["n_steps"])
        whole = per_episode.get(episode_id, 0) == n_steps
        if n_steps and not (features / f"{episode_id}.npz").is_file():
            whole = False
        if whole:
            episodes.append(row)
        else:
            print(f"recover: {episode_id} is incomplete on disk; it will run again", flush=True)
    keep = {str(row["episode_id"]) for row in episodes}
    if episodes_path.exists():
        _rewrite(episodes_path, episodes)
    if steps_path.exists():
        _rewrite(steps_path, [step for step in all_steps if step["episode_id"] in keep])
    if features.is_dir():
        for shard in features.glob("*.npz"):
            if shard.stem not in keep:
                shard.unlink()
    return episodes


class EpisodeWriter:
    def __init__(self, split_dir: Path, total: int, done: int, mirror: Mirror, label: str) -> None:
        self.split_dir = split_dir
        self.features = split_dir / "features"
        self.features.mkdir(parents=True, exist_ok=True)
        self.total = total
        self.done = done
        self.mirror = mirror
        self.label = label
        self.wins = 0
        self.start = time.monotonic()
        self.session_done = 0

    def commit(self, episode: EpisodeLog) -> None:
        if episode.steps:
            pre = np.stack([step.pre_feature for step in episode.steps]).astype(np.float16)
            post = np.stack([step.post_feature for step in episode.steps]).astype(np.float16)
            target = self.features / f"{episode.episode_id}.npz"
            temporary = target.with_name(target.name + ".tmp")
            with temporary.open("wb") as handle:
                np.savez(handle, pre=pre, post=post)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        _append(
            self.split_dir / "steps.jsonl",
            [step_record(episode, step) for step in episode.steps],
        )
        _append(self.split_dir / "episodes.jsonl", [episode_record(episode)])
        self.done += 1
        self.session_done += 1
        self.wins += int(episode.success)
        elapsed = time.monotonic() - self.start
        print(
            f"[{self.label}] {self.done}/{self.total} {episode.task_type} "
            f"success={episode.success} steps={episode.n_steps} "
            f"session_wins={self.wins}/{self.session_done} "
            f"{elapsed / self.session_done:.1f}s/ep",
            flush=True,
        )
        self.mirror.maybe_sync()


# ------------------------------------------------------------------------------ metrics
def split_metrics(
    episodes: list[dict[str, Any]], steps: list[dict[str, Any]], seed: int
) -> dict[str, Any]:
    """Success, no-op rate and parse failures, overall and by task type, with 95% bootstrap
    intervals over games (step rates use a cluster bootstrap)."""
    noops: dict[str, int] = {}
    fails: dict[str, int] = {}
    for row in steps:
        episode_id = str(row["episode_id"])
        noops[episode_id] = noops.get(episode_id, 0) + int(bool(row["is_noop"]))
        fails[episode_id] = fails.get(episode_id, 0) + int(not row.get("parse_ok", True))

    def block(rows: list[dict[str, Any]]) -> dict[str, Any]:
        wins = [1.0 if row["success"] else 0.0 for row in rows]
        lengths = [float(row["n_steps"]) for row in rows]
        noop = [float(noops.get(str(row["episode_id"]), 0)) for row in rows]
        fail = [float(fails.get(str(row["episode_id"]), 0)) for row in rows]
        success = bootstrap_mean_ci(wins, seed)
        noop_rate = bootstrap_ratio_ci(noop, lengths, seed)
        parse = bootstrap_ratio_ci(fail, lengths, seed)
        return {
            "n_games": len(rows),
            "n_wins": int(sum(wins)),
            "n_steps": int(sum(lengths)),
            "mean_steps": float(np.mean(lengths)) if lengths else 0.0,
            "success": success[0],
            "success_ci": [success[1], success[2]],
            "noop_rate": noop_rate[0],
            "noop_rate_ci": [noop_rate[1], noop_rate[2]],
            "parse_fail_rate": parse[0],
            "parse_fail_rate_ci": [parse[1], parse[2]],
        }

    return {
        "overall": block(episodes),
        "by_task_type": {
            task_type: block([row for row in episodes if row["task_type"] == task_type])
            for task_type in TASK_TYPES
        },
    }


# ------------------------------------------------------------------------------ engine
class C0Engine:
    """Loads the policy once, on first use, and runs each split through the same path."""

    def __init__(self, config: HunchConfig, run_dir: Path, seed: int, mirror: Mirror) -> None:
        check_c0(config)
        self.config = config
        self.run_dir = run_dir
        self.seed = seed
        self.mirror = mirror
        catalog = load_catalog(config, run_dir)
        self.splits = c0_splits(catalog, load_holdout(config.env.holdout), config.env.dev_games)
        self._policy: Policy | None = None
        self.adapter_id = "unloaded"

    def policy(self) -> Policy:
        if self._policy is None:
            self._policy, self.adapter_id = build_policy(self.config, self.seed)
        return self._policy

    def train_games(self) -> list[GameEntry]:
        rng = random.Random(stable_seed(f"c0:train:{self.seed}"))
        return stratified(self.splits["train"], self.config.env.day_episodes, rng)

    def run_split(
        self,
        split_dir: Path,
        games: list[GameEntry],
        rollout: RolloutConfig,
        base_seed: int,
    ) -> dict[str, Any]:
        ids = [entry.game_id for entry in games]
        plan_path = split_dir / "plan.json"
        split_dir.mkdir(parents=True, exist_ok=True)
        if plan_path.exists():
            if read_json(plan_path)["games"] != ids:
                raise RuntimeError(f"{plan_path} differs from this config; refusing to mix runs")
        else:
            write_json(plan_path, {"games": ids, "split": rollout.split})
        committed = recover(split_dir)
        done = {str(row["game_id"]) for row in committed}
        todo = [game_id for game_id in ids if game_id not in done]
        if todo:
            policy = self.policy()
            rollout.adapter_id = self.adapter_id
            writer = EpisodeWriter(split_dir, len(ids), len(done), self.mirror, rollout.split)
            run_stream(
                todo,
                policy=policy,
                gut=ColdGut(),
                rollout=rollout,
                base_seed=base_seed,
                width=self.config.env.parallel,
                env_factory=env_factory(self.config),
                on_episode=writer.commit,
                stream_seed=stable_seed(f"{base_seed}:{rollout.split}:{len(done)}"),
            )
            self.mirror.sync()
        episodes = recover(split_dir)
        if sorted(str(row["game_id"]) for row in episodes) != sorted(ids):
            raise RuntimeError(f"{split_dir}: committed games do not match the plan")
        steps = _read_lines(split_dir / "steps.jsonl")
        metrics = split_metrics(episodes, steps, self.seed)
        write_json(split_dir / "metrics.json", metrics)
        return metrics
