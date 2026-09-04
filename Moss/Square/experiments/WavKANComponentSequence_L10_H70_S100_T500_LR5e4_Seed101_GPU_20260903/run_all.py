"""Run the original control and three independent WavKAN arms sequentially."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from initialization import CANONICAL_SNAPSHOT
from protocol import ARMS


PROJECT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--initialization", type=Path, default=CANONICAL_SNAPSHOT)
    return parser.parse_args()


def run_logged(command, log_path, environment):
    with log_path.open("x") as log:
        process = subprocess.Popen(
            command,
            cwd=PROJECT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return process.wait()


def main():
    args = parse_args()
    if os.environ.get("TF_USE_LEGACY_KERAS") != "1":
        raise RuntimeError("Set TF_USE_LEGACY_KERAS=1 before starting this launcher")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to exactly one GPU before starting")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    logs = output_root / "logs"
    logs.mkdir()
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    started_at = datetime.now().astimezone()
    wall_started = time.perf_counter()
    runs = []
    for arm in ARMS:
        output = output_root / arm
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
            str(args.initialization.resolve()),
        ]
        arm_started_at = datetime.now().astimezone()
        arm_wall_started = time.perf_counter()
        print(f"LAUNCH_ARM arm={arm} output={output}", flush=True)
        return_code = run_logged(command, logs / f"{arm}.log", environment)
        runs.append(
            {
                "arm": arm,
                "output": str(output),
                "command": command,
                "started_at": arm_started_at.isoformat(),
                "finished_at": datetime.now().astimezone().isoformat(),
                "process_wall_seconds": time.perf_counter() - arm_wall_started,
                "return_code": return_code,
                "completed": return_code == 0,
            }
        )
        print(f"ARM_EXIT arm={arm} return_code={return_code}", flush=True)
    payload = {
        "arms": list(ARMS),
        "execution": "sequential independent processes on the same visible CUDA GPU",
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "chunking_active": False,
        "retry_or_fallback": False,
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now().astimezone().isoformat(),
        "total_wall_seconds": time.perf_counter() - wall_started,
        "runs": runs,
    }
    with (output_root / "launcher_timing.json").open("x") as handle:
        json.dump(payload, handle, indent=2)
    failures = [run for run in runs if not run["completed"]]
    print(
        f"ALL_ARMS_ATTEMPTED completed={len(runs)-len(failures)}/{len(runs)} "
        f"total_wall_seconds={payload['total_wall_seconds']:.3f}",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
