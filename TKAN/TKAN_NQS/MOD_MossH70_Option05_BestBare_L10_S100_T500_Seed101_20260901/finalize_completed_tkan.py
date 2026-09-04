"""Finalize a complete TKAN training CSV after a post-checkpoint metadata error."""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from protocol import ARM_CONFIGS


PROJECT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arm",
        required=True,
        choices=("option5_mod", "best_bare_mod"),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    with (args.output / "protocol.json").open() as handle:
        protocol = json.load(handle)
    with (args.output / "training.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 500:
        raise RuntimeError(f"expected 500 completed rows, observed {len(rows)}")
    if [int(row["step"]) for row in rows] != list(range(1, 501)):
        raise RuntimeError("training steps are not exactly 1 through 500")
    checkpoint_data = args.output / "checkpoint/model.data-00000-of-00001"
    checkpoint_index = args.output / "checkpoint/model.index"
    if not checkpoint_data.is_file() or not checkpoint_index.is_file():
        raise RuntimeError("completed checkpoint files are missing")

    energies = np.asarray([row["energy_per_site"] for row in rows], np.float64)
    log_probabilities = np.asarray(
        [row["mean_log_probability"] for row in rows], np.float64
    )
    step_seconds = np.asarray([row["step_seconds"] for row in rows], np.float64)
    numeric_columns = (
        "energy_per_site",
        "energy_std_per_site",
        "energy_imaginary_per_site",
        "loss",
        "mean_log_probability",
        "learning_rate",
        "step_seconds",
    )
    for column in numeric_columns:
        values = np.asarray([row[column] for row in rows], np.float64)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"non-finite value in completed column {column}")

    positive_jumps = np.diff(energies)
    config = ARM_CONFIGS[args.arm]
    finalizer_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = {
        **protocol,
        "training_rows": len(rows),
        "preflight_sample_shape": [2, 100],
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_energy_std_per_site": float(np.std(energies[-50:], ddof=1)),
        "largest_positive_energy_jump_per_site": float(np.max(positive_jumps)),
        "largest_positive_energy_jump_step": int(np.argmax(positive_jumps) + 2),
        "final_minus_first_energy_per_site": float(energies[-1] - energies[0]),
        "delta_last_10_vs_parent_per_site": float(
            np.mean(energies[-10:])
            - config["parent_last_10_energy_per_site"]
        ),
        "final_sampled_entropy_proxy_nats": float(-log_probabilities[-1]),
        "last_10_mean_sampled_entropy_proxy_nats": float(
            -np.mean(log_probabilities[-10:])
        ),
        "training_seconds": float(np.sum(step_seconds)),
        "training_wall_seconds": None,
        "first_step_seconds": float(step_seconds[0]),
        "post_trace_median_step_seconds": float(np.median(step_seconds[1:])),
        "wall_seconds": None,
        "finished_at": None,
        "checkpoint": str(args.output / "checkpoint/model"),
        "trainable_variable_devices": protocol["visible_gpus"],
        "post_run_finalization": {
            "status": "training_and_checkpoint_complete_result_reconstructed",
            "reason": (
                "the original runner raised AttributeError while reading the "
                "Keras Variable device after saving the checkpoint"
            ),
            "trajectory_rerun": False,
            "training_wall_time_recoverable": False,
            "finalized_at": datetime.now().astimezone().isoformat(),
            "finalizer_sha256": finalizer_hash,
        },
    }
    with (args.output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)
    print(
        f"FINALIZED arm={args.arm} rows={len(rows)} "
        f"last10={result['last_10_mean_energy_per_site']:.8f} "
        f"training_seconds={result['training_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
