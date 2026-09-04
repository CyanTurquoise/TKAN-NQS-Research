"""Run and freshly evaluate all four arms in independent processes."""

import argparse
import json
import os
import subprocess
import sys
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
        return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def main():
    args = parse_args()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    logs = output_root / "logs"
    logs.mkdir()
    initialization = args.initialization.resolve()
    manifest = args.initialization_manifest.resolve()
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["KERAS_BACKEND"] = "tensorflow"
    started_at = datetime.now().astimezone()
    commands = []

    equivalence_command = [
        sys.executable,
        "-u",
        "-B",
        str(PROJECT / "run_equivalence.py"),
        "--initialization",
        str(initialization),
        "--output",
        str(output_root / "equivalence.json"),
    ]
    commands.append(equivalence_command)
    run_logged(equivalence_command, logs / "equivalence.log", environment)

    for arm in ARMS:
        arm_dir = output_root / arm
        train_command = [
            sys.executable,
            "-u",
            "-B",
            str(PROJECT / "run_experiment.py"),
            "--arm",
            arm,
            "--initialization",
            str(initialization),
            "--initialization-manifest",
            str(manifest),
            "--output",
            str(arm_dir),
        ]
        commands.append(train_command)
        run_logged(train_command, logs / f"{arm}.train.log", environment)
        evaluate_command = [
            sys.executable,
            "-u",
            "-B",
            str(PROJECT / "evaluate_checkpoint.py"),
            "--arm",
            arm,
            "--initialization",
            str(initialization),
            "--run-dir",
            str(arm_dir),
        ]
        commands.append(evaluate_command)
        run_logged(evaluate_command, logs / f"{arm}.evaluation.log", environment)

    record = {
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now().astimezone().isoformat(),
        "python": sys.executable,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "initialization": str(initialization),
        "initialization_manifest": str(manifest),
        "arms": list(ARMS),
        "commands": commands,
    }
    (output_root / "orchestration.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    print(f"ALL_ARMS_DONE output_root={output_root}", flush=True)


if __name__ == "__main__":
    main()
