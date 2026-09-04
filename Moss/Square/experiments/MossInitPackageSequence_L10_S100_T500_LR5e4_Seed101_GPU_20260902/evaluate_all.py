"""Evaluate all four initialization-package sequence checkpoints."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from protocol import ARMS


PROJECT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--initialization", type=Path, required=True)
    args = parser.parse_args()
    for arm in ARMS:
        command = [
            sys.executable,
            "-u",
            "-B",
            str(PROJECT / "evaluate_checkpoint.py"),
            "--arm",
            arm,
            "--run-dir",
            str(args.run_root / arm),
            "--initialization",
            str(args.initialization),
        ]
        print(f"EVALUATE_ARM arm={arm}", flush=True)
        subprocess.run(command, check=True, env=os.environ.copy())


if __name__ == "__main__":
    main()
