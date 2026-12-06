"""One page per night, including nights the gate rejected."""

from __future__ import annotations

from pathlib import Path

from hunch.storage import read_json, read_jsonl


def render_report(cycle_dir: Path) -> str:
    sections = [
        f"# Sleep report {cycle_dir.name}",
        "",
        "Mock backend. These numbers are plumbing, not ALFWorld results.",
        "",
    ]
    triage = cycle_dir / "triage" / "selection.json"
    if triage.exists():
        payload = read_json(triage)
        sections.append("## Replay")
        sections.append("")
        for name, ids in sorted(payload.get("by_category", {}).items()):
            sections.append(f"- {name}: {len(ids)}")
        alarm_count = len(payload.get("false_alarm_ids", []))
        sections.append(f"- false alarms held for recalibration: {alarm_count}")
        sections.append("")
    dreams = read_jsonl(cycle_dir / "dream" / "dreams.jsonl")
    if dreams:
        verified = sum(1 for row in dreams if row.get("verified"))
        sections.append("## Dreams")
        sections.append("")
        sections.append(f"Verified {verified} of {len(dreams)} continuations.")
        sections.append("")
    else:
        sections.append("## Dreams")
        sections.append("")
        sections.append("No continuations this night.")
        sections.append("")
    skills = cycle_dir / "distill" / "skills.json"
    if skills.exists():
        rows = read_json(skills)
        promoted = [row for row in rows if row.get("promoted")]
        sections.append("## Skills")
        sections.append("")
        sections.append(f"Promoted {len(promoted)} of {len(rows)} candidates.")
        for row in promoted:
            sections.append(f"- {row.get('name', row.get('id'))} ({row.get('task_type')})")
        sections.append("")
    adapter = cycle_dir / "train" / "adapter.json"
    if adapter.exists():
        row = read_json(adapter)
        sections.append("## Training")
        sections.append("")
        sections.append(
            f"Adapter `{row.get('id')}` loss {row.get('train_loss')} "
            f"failure probability {row.get('failure_prob')}."
        )
        sections.append("")
    drift = cycle_dir / "refresh" / "probes" / "drift.json"
    if drift.exists():
        row = read_json(drift)
        sections.append("## Probe drift")
        sections.append("")
        sections.append(f"Validation AUROC: {row.get('val_auroc')}")
        sections.append(f"Stale probe on the new adapter: {row.get('stale_auroc')}")
        sections.append("")
    decision = cycle_dir / "gate" / "decision.json"
    if decision.exists():
        row = read_json(decision)
        outcome = "accepted" if row.get("accepted") else "rejected"
        sections.append("## Gate")
        sections.append("")
        sections.append(f"Update {outcome}: {row.get('reason')} (retries {row.get('retries')}).")
        sections.append(
            f"Success {row.get('prev_success')} -> {row.get('new_success')}, "
            f"no-op {row.get('prev_noop')} -> {row.get('new_noop')}."
        )
        sections.append("")
    if not decision.exists():
        sections.append("## Gate")
        sections.append("")
        sections.append("No gate decision was recorded.")
        sections.append("")
    return "\n".join(sections).rstrip() + "\n"


def write_report(cycle_dir: Path) -> Path:
    path = cycle_dir / "sleep_report.md"
    path.write_text(render_report(cycle_dir))
    return path
