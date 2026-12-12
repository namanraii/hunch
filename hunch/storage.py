"""JSON helpers and fp16 feature shards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from hunch.records import EpisodeLog


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def load_wake(wake_dir: Path) -> list[EpisodeLog]:
    """Rebuild episodes from the wake JSONL. Features stay in the npz shards."""
    from hunch.records import EpisodeLog, StepLog

    episode_rows = {str(row["episode_id"]): row for row in read_jsonl(wake_dir / "episodes.jsonl")}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in read_jsonl(wake_dir / "steps.jsonl"):
        grouped.setdefault(str(row["episode_id"]), []).append(row)
    loaded: list[EpisodeLog] = []
    for episode_id, row in episode_rows.items():
        steps: list[StepLog] = []
        for step in sorted(grouped.get(episode_id, []), key=lambda item: int(item["t"])):
            steps.append(
                StepLog(
                    t=int(step["t"]),
                    action=str(step["action"]),
                    thought=str(step["thought"]),
                    observation=str(step["observation"]),
                    scene=str(step["scene"]),
                    is_noop=bool(step["is_noop"]),
                    is_loop=bool(step["is_loop"]),
                    success=bool(step["success"]),
                    state_id=str(step["state_id"]),
                    p_fail=float(step["p_fail"]),
                    p_noop=float(step["p_noop"]),
                    p_loop=float(step["p_loop"]),
                    p_post=None if step["p_post"] is None else float(step["p_post"]),
                    intervention_level=int(step["intervention_level"]),
                    intervention_reason=str(step["intervention_reason"]),
                    n_candidates=int(step["n_candidates"]),
                    tokens_in=int(step["tokens_in"]),
                    tokens_out=int(step["tokens_out"]),
                    latency_ms=float(step["latency_ms"]),
                    skills_injected=list(step["skills_injected"]),
                    skill_ids=list(step["skill_ids"]),
                    prompt_hash=str(step["prompt_hash"]),
                    pre_feature=np.zeros(1, dtype=np.float32),
                    post_feature=np.zeros(1, dtype=np.float32),
                    parse_ok=bool(step.get("parse_ok", True)),
                    raw_text=str(step.get("raw_text", "")),
                )
            )
        loaded.append(
            EpisodeLog(
                episode_id=episode_id,
                game_id=str(row["game_id"]),
                task_type=str(row["task_type"]),
                task=str(row["task"]),
                split=str(row["split"]),
                seed=int(row["seed"]),
                condition=str(row["condition"]),
                cycle=int(row["cycle"]),
                adapter_id=None if row["adapter_id"] is None else str(row["adapter_id"]),
                probe_id=None if row["probe_id"] is None else str(row["probe_id"]),
                skill_version=int(row["skill_version"]),
                success=bool(row["success"]),
                initial_observation=str(row["initial_observation"]),
                steps=steps,
            )
        )
    return loaded


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, sort_keys=True) for row in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def write_features(directory: Path, episodes: list[EpisodeLog]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for episode in episodes:
        if not episode.steps:
            continue
        pre = np.stack([step.pre_feature for step in episode.steps]).astype(np.float16)
        post = np.stack([step.post_feature for step in episode.steps]).astype(np.float16)
        np.savez(directory / f"{episode.episode_id}.npz", pre=pre, post=post)


def read_features(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as shard:
        pre = np.asarray(shard["pre"], dtype=np.float64)
        post = np.asarray(shard["post"], dtype=np.float64)
    return pre, post
