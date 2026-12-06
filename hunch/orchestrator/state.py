"""Run pointer. Phase DONE files are the source of truth for resume."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from hunch.storage import atomic_write


@dataclass
class RunState:
    condition: str
    seed: int
    adapter_id: str | None
    failure_prob: float
    probe_dir: str | None
    skill_version: int
    template_hash: str
    next_cycle: int


def load_state(
    path: Path, *, condition: str, seed: int, failure_prob: float, template_hash: str
) -> RunState:
    if not path.exists():
        return RunState(
            condition=condition,
            seed=seed,
            adapter_id=None,
            failure_prob=failure_prob,
            probe_dir=None,
            skill_version=0,
            template_hash=template_hash,
            next_cycle=0,
        )
    raw = json.loads(path.read_text())
    return RunState(
        condition=str(raw["condition"]),
        seed=int(raw["seed"]),
        adapter_id=None if raw["adapter_id"] is None else str(raw["adapter_id"]),
        failure_prob=float(raw["failure_prob"]),
        probe_dir=None if raw["probe_dir"] is None else str(raw["probe_dir"]),
        skill_version=int(raw["skill_version"]),
        template_hash=str(raw["template_hash"]),
        next_cycle=int(raw["next_cycle"]),
    )


def save_state(path: Path, state: RunState) -> None:
    atomic_write(path, json.dumps(asdict(state), indent=2, sort_keys=True) + "\n")
