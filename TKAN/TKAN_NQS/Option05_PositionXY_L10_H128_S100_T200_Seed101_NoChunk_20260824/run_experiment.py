"""Run the isolated position-conditioned option-5 experiment."""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
NO_CHUNK_SOURCE = (
    PROJECT.parent / "Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822"
)
sys.path.insert(1, str(NO_CHUNK_SOURCE))

from model import PositionSnakeTKANNQS, model_config  # noqa: E402
from physics import HeisenbergHamiltonian  # noqa: E402
from protocol import (  # noqa: E402
    ARM_ID,
    LATTICE_SIZE,
    LEARNING_RATE,
    PRINT_EVERY,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from train import best_energy, train_steps  # noqa: E402
from verify_sources import verified_source_manifest  # noqa: E402


OUTPUT = (
    PROJECT
    / "results/position_xy_l10_h128_s100_t200_seed101_20260824"
    / ARM_ID
)


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = verified_source_manifest()
    started = time.time()

    model = PositionSnakeTKANNQS(
        lattice_size=LATTICE_SIZE,
        units=UNITS,
        seed=SEED,
    )
    hamiltonian = HeisenbergHamiltonian(LATTICE_SIZE)
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
    protocol = experiment_protocol(
        model_config(UNITS),
        model.parameter_count,
        sources,
    )
    with (OUTPUT / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)

    print(
        f"RUN_START arm={ARM_ID} L={LATTICE_SIZE} steps={STEPS} "
        f"samples={TRAIN_SAMPLES} lr={LEARNING_RATE} "
        f"parameters={model.parameter_count} input_dim=4 "
        f"gpus={tf.config.list_physical_devices('GPU')}",
        flush=True,
    )
    rows = train_steps(
        model,
        hamiltonian,
        optimizer,
        STEPS,
        samples_per_step=TRAIN_SAMPLES,
        learning_rate=lambda step: LEARNING_RATE,
        print_every=PRINT_EVERY,
    )
    write_csv(OUTPUT / "training.csv", rows)

    checkpoint_dir = OUTPUT / "checkpoint"
    checkpoint_dir.mkdir()
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer).write(
        str(checkpoint_dir / "model")
    )
    energies = np.asarray([row["energy_per_site"] for row in rows])
    result = {
        **protocol,
        "training_rows": len(rows),
        "first_energy_per_site": rows[0]["energy_per_site"],
        "final_energy_per_site": rows[-1]["energy_per_site"],
        "best_energy_per_site": best_energy(rows),
        "trailing_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "final_minus_first_energy_per_site": (
            rows[-1]["energy_per_site"] - rows[0]["energy_per_site"]
        ),
        "first_step_seconds": rows[0]["step_seconds"],
        "post_trace_mean_step_seconds": float(
            np.mean([row["step_seconds"] for row in rows[1:]])
        ),
        "training_seconds": sum(row["step_seconds"] for row in rows),
        "wall_seconds": time.time() - started,
        "checkpoint": checkpoint,
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
    }
    with (OUTPUT / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"RUN_DONE arm={ARM_ID} first={result['first_energy_per_site']:.8f} "
        f"final={result['final_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} "
        f"tail10={result['trailing_10_mean_energy_per_site']:.8f} "
        f"training_seconds={result['training_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
