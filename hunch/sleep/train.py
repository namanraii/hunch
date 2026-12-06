"""Mock trainer.

The GPU path is QLoRA. Here the 'adapter' is a failure probability the heuristic reads.
A fault-injected night writes an adapter that always fails, including on the half-lr retry,
so the canary gate has a deterministic regression to reject.
"""

from __future__ import annotations

from typing import Any

from hunch.textutil import sha256_text


def train_adapter(
    rows: list[dict[str, Any]],
    *,
    parent_id: str | None,
    parent_failure_prob: float,
    cycle: int,
    config: dict[str, Any],
    fault_inject: bool,
    half_lr: bool,
    improvement_step: float,
) -> dict[str, Any]:
    if any(row.get("verified") is not True for row in rows):
        raise ValueError("trainer refused a row that was not environment-verified")
    verified = len(rows)
    frac = 1.0 if verified == 0 else 1.0
    if fault_inject:
        failure_prob = 1.0
        loss = 1.0
    else:
        delta = improvement_step * (0.5 if half_lr else 1.0) * frac
        failure_prob = max(0.0, parent_failure_prob - delta)
        loss = max(0.0, parent_failure_prob - failure_prob)
    digest = sha256_text(f"{cycle}:{parent_id}:{verified}:{half_lr}:{fault_inject}")[:8]
    attempt = "r" if half_lr else "a"
    return {
        "id": f"ada_c{cycle}_{attempt}_{digest}",
        "parent_id": parent_id,
        "cycle": cycle,
        "data_manifest": f"cycle_{cycle:03d}/train/dataset.jsonl",
        "train_config": config,
        "train_loss": loss,
        "failure_prob": failure_prob,
        "status": "candidate",
        "n_rows": verified,
        "half_lr": half_lr,
        "fault_inject": fault_inject,
        "canary_metrics": None,
    }
