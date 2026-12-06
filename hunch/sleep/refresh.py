"""Refit probes on the new adapter. The stale probe is scored only to measure drift."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hunch.gut.probes import fit_head, safe_auroc, save_probes
from hunch.storage import read_features, read_jsonl


def refit_probes(
    wake_dir: Path,
    out_dir: Path,
    *,
    episode_ids: set[str] | None,
    adapter_id: str,
    template_hash: str,
    layers: list[int],
    calibrate: str,
    seed: int,
    previous_dir: Path | None,
) -> dict[str, object]:
    matrix = _matrix(wake_dir, episode_ids)
    models = {}
    metrics: dict[str, object] = {}
    for name, kind in (
        ("pre_fail", "pre"),
        ("pre_noop", "pre"),
        ("pre_loop", "pre"),
        ("post_noop", "post"),
    ):
        features, labels, groups = matrix[name]
        models[name] = fit_head(
            features,
            labels,
            groups,
            name=name,
            adapter_id=adapter_id,
            template_hash=template_hash,
            layers=layers,
            kind="linear",
            seed=seed,
            calibrate=calibrate,
        )
        metrics[name] = models[name].val_auroc
        del kind
    save_probes(out_dir, models)
    drift = _drift(previous_dir, matrix)
    drift_payload = {"val_auroc": metrics, "stale_auroc": drift}
    (out_dir / "drift.json").write_text(json.dumps(drift_payload, indent=2) + "\n")
    return {"val_auroc": metrics, "stale_auroc": drift}


def _matrix(
    wake_dir: Path, episode_ids: set[str] | None
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    episodes = {str(row["episode_id"]): row for row in read_jsonl(wake_dir / "episodes.jsonl")}
    steps = read_jsonl(wake_dir / "steps.jsonl")
    pre_rows: list[np.ndarray] = []
    post_rows: list[np.ndarray] = []
    fail: list[int] = []
    noop: list[int] = []
    loop: list[int] = []
    groups: list[str] = []
    feature_dir = wake_dir / "features"
    for episode_id, episode in episodes.items():
        if episode_ids is not None and episode_id not in episode_ids:
            continue
        shard = feature_dir / f"{episode_id}.npz"
        if not shard.exists():
            continue
        pre, post = read_features(shard)
        episode_steps = [step for step in steps if step["episode_id"] == episode_id]
        episode_steps.sort(key=lambda step: int(step["t"]))
        width = min(len(episode_steps), len(pre), len(post))
        failed = 0 if episode["success"] else 1
        for index in range(width):
            pre_rows.append(pre[index])
            post_rows.append(post[index])
            fail.append(failed)
            noop.append(1 if episode_steps[index]["is_noop"] else 0)
            loop.append(1 if episode_steps[index]["is_loop"] else 0)
            groups.append(str(episode["game_id"]))
    if not pre_rows:
        empty = np.zeros((0, 1))
        labels = np.zeros(0, dtype=np.int64)
        group_arr = np.array([], dtype=str)
        pack = (empty, labels, group_arr)
        return {name: pack for name in ("pre_fail", "pre_noop", "pre_loop", "post_noop")}
    pre_x = np.vstack(pre_rows)
    post_x = np.vstack(post_rows)
    group_arr = np.array(groups)
    fail_y = np.array(fail, dtype=np.int64)
    noop_y = np.array(noop, dtype=np.int64)
    loop_y = np.array(loop, dtype=np.int64)
    return {
        "pre_fail": (pre_x, fail_y, group_arr),
        "pre_noop": (pre_x, noop_y, group_arr),
        "pre_loop": (pre_x, loop_y, group_arr),
        "post_noop": (post_x, noop_y, group_arr),
    }


def _drift(
    previous_dir: Path | None,
    matrix: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, float | None]:
    if previous_dir is None or not (previous_dir / "meta.json").exists():
        return {}
    from hunch.gut.probes import load_probes

    meta = json.loads((previous_dir / "meta.json").read_text())
    try:
        old = load_probes(previous_dir, str(meta["adapter_id"]), str(meta["template_hash"]))
    except (OSError, KeyError, ValueError):
        return {}
    scores: dict[str, float | None] = {}
    for name, model in old.items():
        features, labels, _groups = matrix.get(name, (np.zeros((0, 1)), np.zeros(0), np.array([])))
        if len(labels) == 0 or model.constant is not None:
            scores[name] = None
            continue
        try:
            predicted = np.array([model.predict_proba(row) for row in features])
        except (ValueError, RuntimeError):
            scores[name] = None
            continue
        scores[name] = safe_auroc(labels, predicted)
    return scores
