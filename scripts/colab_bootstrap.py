"""Colab/Kaggle entrypoint for the CPU loop.

The GPU spike (ALFWorld, Qwen in 4-bit, a QLoRA smoke test) is Phase 0 and is not
run here. On a T4 notebook, install the package and call this with --mini first.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mini", action="store_true", help="run configs/mini.yaml")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print("HUNCH CPU bootstrap")
    print(f"python {sys.version.split()[0]}")
    print("ALFWorld and Qwen are not installed by this script.")
    if not args.mini:
        return
    subprocess.run(
        [
            sys.executable,
            "-m",
            "hunch",
            "run",
            "--config",
            str(root / "configs" / "mini.yaml"),
            "--seed",
            str(args.seed),
            "--resume",
        ],
        check=True,
        cwd=root,
    )


if __name__ == "__main__":
    main()
