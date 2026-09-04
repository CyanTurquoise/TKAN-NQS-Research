"""Run the source-verified fresh parityAffect L10 H64 baseline control."""

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
sys.path.insert(0, str(WORKSPACE))

from parityAffect.model import PeriodicRNN  # noqa: E402
from parityAffect.physics import HeisenbergHamiltonian  # noqa: E402
from parityAffect.train import best_energy, train_steps  # noqa: E402

from protocol import (  # noqa: E402
    ARM,
    BOND_CHUNK,
    ENERGY_SAMPLE_CHUNK,
    EXPECTED_SOURCE_HASHES,
    LATTICE_SIZE,
    LEARNING_RATE,
    PRINT_EVERY,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_source_dependencies():
    dependencies = {}
    for relative_path, expected_hash in EXPECTED_SOURCE_HASHES.items():
        path = WORKSPACE / relative_path
        observed_hash = sha256(path)
        if observed_hash != expected_hash:
            raise RuntimeError(
                f"source hash mismatch for {relative_path}: "
                f"expected {expected_hash}, observed {observed_hash}"
            )
        dependencies[relative_path] = {
            "sha256": observed_hash,
            "role": {
                "parityAffect/model.py": "unchanged baseline RNN",
                "parityAffect/physics.py": "unchanged periodic Heisenberg local energy",
                "parityAffect/train.py": "unchanged VMC covariance-gradient update",
            }[relative_path],
        }
    return dependencies


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lattice-size", type=int, default=LATTICE_SIZE)
    parser.add_argument("--units", type=int, default=UNITS)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--samples", type=int, default=TRAIN_SAMPLES)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--energy-sample-chunk", type=int, default=ENERGY_SAMPLE_CHUNK)
    parser.add_argument("--bond-chunk", type=int, default=BOND_CHUNK)
    parser.add_argument("--print-every", type=int, default=PRINT_EVERY)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run_started_at = datetime.now().astimezone()
    wall_started = time.time()

    source_dependencies = verified_source_dependencies()
    protocol = experiment_protocol(source_dependencies)
    protocol.update(
        {
            "lattice_size": args.lattice_size,
            "num_spins": args.lattice_size * args.lattice_size,
            "units": args.units,
            "samples_per_step": args.samples,
            "steps": args.steps,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "energy_sample_chunk": args.energy_sample_chunk,
            "num_energy_chunks": args.samples // args.energy_sample_chunk,
            "bond_chunk": args.bond_chunk,
            "print_every": args.print_every,
            "started_at": run_started_at.isoformat(),
            "tensorflow_version": tf.__version__,
            "visible_gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
        }
    )
    with (args.output / "protocol.json").open("w") as handle:
        json.dump(protocol, handle, indent=2)

    model = PeriodicRNN(
        args.lattice_size,
        arm=ARM,
        units=args.units,
        seed=args.seed,
    )
    hamiltonian = HeisenbergHamiltonian(args.lattice_size, args.bond_chunk)
    optimizer = tf.keras.optimizers.Adam(args.learning_rate)

    print(
        f"RUN_START arm={ARM} L={args.lattice_size} H={args.units} "
        f"steps={args.steps} samples={args.samples} lr={args.learning_rate} "
        f"seed={args.seed} parameters={model.parameter_count} "
        f"gpus={tf.config.list_physical_devices('GPU')}",
        flush=True,
    )
    training_wall_started = time.time()
    rows = train_steps(
        model,
        hamiltonian,
        optimizer,
        args.steps,
        samples_per_step=args.samples,
        energy_sample_chunk=args.energy_sample_chunk,
        learning_rate=lambda step: args.learning_rate,
        print_every=args.print_every,
    )
    training_wall_seconds = time.time() - training_wall_started
    write_csv(args.output / "training.csv", rows)

    checkpoint_dir = args.output / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer).write(
        str(checkpoint_dir / "model")
    )
    energies = np.asarray([row["energy_per_site"] for row in rows], dtype=np.float64)
    finished_at = datetime.now().astimezone()
    result = {
        **protocol,
        "parameter_count": model.parameter_count,
        "training_rows": len(rows),
        "first_energy_per_site": rows[0]["energy_per_site"],
        "final_energy_per_site": rows[-1]["energy_per_site"],
        "best_energy_per_site": best_energy(rows),
        "final_minus_first_energy_per_site": (
            rows[-1]["energy_per_site"] - rows[0]["energy_per_site"]
        ),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "training_seconds": float(sum(row["step_seconds"] for row in rows)),
        "training_wall_seconds": training_wall_seconds,
        "wall_seconds": time.time() - wall_started,
        "finished_at": finished_at.isoformat(),
        "checkpoint": checkpoint,
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
    }
    with (args.output / "result.json").open("w") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"RUN_DONE first={result['first_energy_per_site']:.8f} "
        f"final={result['final_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} "
        f"training_seconds={result['training_seconds']:.3f} "
        f"result={args.output / 'result.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
