"""Run the four locked factor-sequence arms in independent processes."""

import argparse
import subprocess
import sys
from pathlib import Path

from protocol import ARMS, LATTICE_SIZE, LEARNING_RATE, PRINT_EVERY, SEED, STEPS, TRAIN_SAMPLES


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_root.mkdir(parents=True)
    runner = Path(__file__).resolve().parent / "run_experiment.py"
    for arm in ARMS:
        output = args.output_root / arm
        command = [
            sys.executable,
            "-u",
            "-B",
            str(runner),
            "--arm",
            arm,
            "--lattice-size",
            str(LATTICE_SIZE),
            "--samples",
            str(TRAIN_SAMPLES),
            "--steps",
            str(STEPS),
            "--learning-rate",
            str(LEARNING_RATE),
            "--seed",
            str(SEED),
            "--print-every",
            str(PRINT_EVERY),
            "--output",
            str(output),
        ]
        print(f"SEQUENCE_ARM_START arm={arm}", flush=True)
        subprocess.run(command, check=True)
        print(f"SEQUENCE_ARM_DONE arm={arm}", flush=True)


if __name__ == "__main__":
    main()
