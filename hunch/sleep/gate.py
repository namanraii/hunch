"""Paired canary gate. A drop past the tolerance rejects the night."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GateDecision:
    accepted: bool
    reason: str
    success_drop_pts: float
    noop_rise_pts: float
    prev_success: float
    new_success: float
    prev_noop: float
    new_noop: float
    retries: int


def judge(
    prev_success: float,
    new_success: float,
    prev_noop: float,
    new_noop: float,
    max_drop_pts: float,
    retries: int = 0,
) -> GateDecision:
    success_drop = (prev_success - new_success) * 100.0
    noop_rise = (new_noop - prev_noop) * 100.0
    reasons: list[str] = []
    if success_drop > max_drop_pts:
        reasons.append(f"success dropped {success_drop:.2f} pts")
    if noop_rise > max_drop_pts:
        reasons.append(f"noop rate rose {noop_rise:.2f} pts")
    if reasons:
        return GateDecision(
            accepted=False,
            reason="; ".join(reasons),
            success_drop_pts=success_drop,
            noop_rise_pts=noop_rise,
            prev_success=prev_success,
            new_success=new_success,
            prev_noop=prev_noop,
            new_noop=new_noop,
            retries=retries,
        )
    return GateDecision(
        accepted=True,
        reason="within tolerance",
        success_drop_pts=success_drop,
        noop_rise_pts=noop_rise,
        prev_success=prev_success,
        new_success=new_success,
        prev_noop=prev_noop,
        new_noop=new_noop,
        retries=retries,
    )
