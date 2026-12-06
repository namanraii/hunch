"""Spec step 1 resume check: kill `hunch run` during wake, resume, count wake episodes.

python scripts/resume_check.py --run-dir /content/drive/MyDrive/hunch/runs/resume_check
"""

from __future__ import annotations

import argparse
import json
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", default="configs/c0_mini.yaml")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.run_dir.exists():
        shutil.rmtree(args.run_dir)
    base = [
        sys.executable,
        "-m",
        "hunch",
        "run",
        "--config",
        args.config,
        "--seed",
        "0",
        "--run-dir",
        str(args.run_dir),
    ]
    wake = args.run_dir / "cycle_000" / "wake"
    proc = subprocess.Popen(base, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    killed_during_wake = False
    deadline = time.time() + 120
    while time.time() < deadline and proc.poll() is None:
        if (wake / "PARTIAL").exists() and not (wake / "DONE").exists():
            proc.send_signal(signal.SIGKILL)
            killed_during_wake = True
            break
        time.sleep(0.001)
    proc.wait()
    after_kill = {
        "partial": (wake / "PARTIAL").exists(),
        "done": (wake / "DONE").exists(),
        "returncode": proc.returncode,
    }
    resumed = subprocess.run(base + ["--resume"], capture_output=True, text=True)
    episodes_file = wake / "episodes.jsonl"
    lines = [line for line in episodes_file.read_text().splitlines() if line.strip()]
    result = {
        "killed_during_wake": killed_during_wake,
        "after_kill": after_kill,
        "resume_returncode": resumed.returncode,
        "resume_stdout": resumed.stdout.strip()[-500:],
        "wake_done": (wake / "DONE").exists(),
        "wake_episodes": len(lines),
        "passed": killed_during_wake and resumed.returncode == 0 and len(lines) == 4,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
