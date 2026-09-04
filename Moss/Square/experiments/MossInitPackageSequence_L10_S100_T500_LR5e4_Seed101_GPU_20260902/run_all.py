"""Run the four cumulative initialization-package sequence arms."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from protocol import ARMS


PROJECT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--initialization-manifest", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if os.environ.get("TF_USE_LEGACY_KERAS") != "1":
        raise RuntimeError("Set TF_USE_LEGACY_KERAS=1 before starting this launcher")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to exactly one GPU before starting")
    args.output_root.mkdir(parents=True, exist_ok=False)
    started_at = datetime.now().astimezone()
    wall_started = time.perf_counter()
    runs = []
    for arm in ARMS:
        output = args.output_root / arm
        command = [
            sys.executable,
            "-u",
            "-B",
            str(PROJECT / "run_experiment.py"),
            "--arm",
            arm,
            "--output",
            str(output),
            "--initialization",
            str(args.initialization),
            "--initialization-manifest",
            str(args.initialization_manifest),
        ]
        seed_started_at = datetime.now().astimezone()
        seed_wall_started = time.perf_counter()
        print(f"LAUNCH_ARM arm={arm} output={output}", flush=True)
        subprocess.run(command, check=True, env=os.environ.copy())
        runs.append(
            {
                "arm": arm,
                "output": str(output),
                "command": command,
                "started_at": seed_started_at.isoformat(),
                "finished_at": datetime.now().astimezone().isoformat(),
                "process_wall_seconds": time.perf_counter() - seed_wall_started,
            }
        )
    payload = {
        "arms": list(ARMS),
        "execution": "sequential on the same visible CUDA GPU",
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now().astimezone().isoformat(),
        "total_wall_seconds": time.perf_counter() - wall_started,
        "runs": runs,
        "initialization": str(args.initialization),
        "initialization_manifest": str(args.initialization_manifest),
    }
    with (args.output_root / "launcher_timing.json").open("x") as handle:
        json.dump(payload, handle, indent=2)
    print(
        f"ALL_ARMS_DONE arms={ARMS} total_wall_seconds={payload['total_wall_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
