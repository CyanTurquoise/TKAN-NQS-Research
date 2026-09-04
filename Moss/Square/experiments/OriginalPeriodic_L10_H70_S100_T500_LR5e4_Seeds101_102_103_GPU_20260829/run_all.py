"""Run the three locked Moss H=70 seeds sequentially on one CUDA GPU."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from protocol import SEEDS


PROJECT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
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
    for seed in SEEDS:
        output = args.output_root / f"seed_{seed}"
        command = [
            sys.executable,
            "-u",
            "-B",
            str(PROJECT / "run_experiment.py"),
            "--seed",
            str(seed),
            "--output",
            str(output),
        ]
        seed_started_at = datetime.now().astimezone()
        seed_wall_started = time.perf_counter()
        print(f"LAUNCH_SEED seed={seed} output={output}", flush=True)
        subprocess.run(command, check=True, env=os.environ.copy())
        runs.append(
            {
                "seed": seed,
                "output": str(output),
                "command": command,
                "started_at": seed_started_at.isoformat(),
                "finished_at": datetime.now().astimezone().isoformat(),
                "process_wall_seconds": time.perf_counter() - seed_wall_started,
            }
        )
    payload = {
        "seeds": list(SEEDS),
        "execution": "sequential on the same visible CUDA GPU",
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now().astimezone().isoformat(),
        "total_wall_seconds": time.perf_counter() - wall_started,
        "runs": runs,
    }
    with (args.output_root / "launcher_timing.json").open("x") as handle:
        json.dump(payload, handle, indent=2)
    print(
        f"ALL_SEEDS_DONE seeds={SEEDS} total_wall_seconds={payload['total_wall_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
