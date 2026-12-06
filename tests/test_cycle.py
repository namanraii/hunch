import subprocess
import sys
from pathlib import Path

from hunch.config import load_config
from hunch.memory.skill_store import SkillStore
from hunch.orchestrator.cycle import run_cycles
from hunch.storage import read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def test_mini_cycle_accepts_resumes_and_exports_skills(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs" / "mini.yaml")
    run = tmp_path / "run"
    state = run_cycles(config, run, seed=0, cycles=1)
    assert state.adapter_id is not None
    assert state.failure_prob == 0.0
    decision = read_json(run / "cycle_000" / "gate" / "decision.json")
    assert decision["accepted"] is True
    assert decision["retries"] == 0
    episodes = read_jsonl(run / "cycle_000" / "wake" / "episodes.jsonl")
    assert len(episodes) == 8
    assert all(episode["success"] for episode in episodes)
    rows = read_jsonl(run / "cycle_000" / "train" / "dataset.jsonl")
    assert rows and all(row["verified"] is True for row in rows)
    assert all("did not work" not in row["prompt"] for row in rows)
    report = (run / "cycle_000" / "sleep_report.md").read_text()
    assert "accepted" in report
    dashboard = (run / "dashboard.html").read_text()
    assert "p_fail" in dashboard
    assert episodes[0]["episode_id"] in dashboard
    store = SkillStore(run / "skills.sqlite")
    try:
        active = [skill for skill in store.list_skills() if skill.status == "active"]
        assert active
        assert all(skill.ab_with_success is not None for skill in active)
        store.export_markdown(tmp_path / "skills")
        assert list((tmp_path / "skills").glob("*.md"))
    finally:
        store.close()
    run_cycles(config, run, seed=0, cycles=1)
    assert len(read_jsonl(run / "cycle_000" / "wake" / "episodes.jsonl")) == 8


def test_fault_injection_rolls_back(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs" / "mini.yaml").model_copy(deep=True)
    config.sleep.train.fault_inject = True
    run = tmp_path / "run"
    state = run_cycles(config, run, seed=0, cycles=1)
    decision = read_json(run / "cycle_000" / "gate" / "decision.json")
    assert decision["accepted"] is False
    assert decision["retries"] == 1
    assert state.adapter_id is None
    assert state.failure_prob == 0.0
    assert "rejected" in (run / "cycle_000" / "sleep_report.md").read_text()
    assert read_json(run / "quarantine.json")["cycles"][0]["cycle"] == 0


def test_partial_phase_is_discarded(tmp_path: Path) -> None:
    run = tmp_path / "run"
    wake = run / "cycle_000" / "wake"
    wake.mkdir(parents=True)
    (wake / "PARTIAL").write_text("partial\n")
    (wake / "junk.txt").write_text("stale\n")
    run_cycles(load_config(ROOT / "configs" / "c0_mini.yaml"), run, seed=0, cycles=1)
    assert not (wake / "junk.txt").exists()
    assert (wake / "DONE").exists()
    assert not (run / "cycle_000" / "gate").exists()
    assert len(read_jsonl(wake / "episodes.jsonl")) == 4


def test_cli_run_and_report(tmp_path: Path) -> None:
    run = tmp_path / "run"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "hunch",
            "run",
            "--config",
            str(ROOT / "configs" / "c0_mini.yaml"),
            "--seed",
            "1",
            "--run-dir",
            str(run),
            "--resume",
        ],
        check=True,
        cwd=ROOT,
    )
    completed = subprocess.run(
        [sys.executable, "-m", "hunch", "report", "--run", str(run)],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert "dashboard.html" in completed.stdout
    assert (run / "dashboard.html").exists()
