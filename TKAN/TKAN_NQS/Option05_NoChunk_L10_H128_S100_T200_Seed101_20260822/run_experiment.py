"""Run the isolated full-batch option-5 experiment."""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
SOURCE_EXPERIMENT = PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
sys.path.insert(1, str(SOURCE_EXPERIMENT))

from model import ExperimentalSnakeTKANNQS, option_config  # noqa: E402
from physics import HeisenbergHamiltonian  # noqa: E402
from protocol import (  # noqa: E402
    ARM_ID,
    LATTICE_SIZE,
    LEARNING_RATE,
    MODEL_OPTION_ID,
    PRINT_EVERY,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from train import best_energy, train_steps  # noqa: E402
from verify_sources import verified_source_manifest  # noqa: E402


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    output_root = PROJECT / "results" / "option05_no_chunk_seed101_20260822"
    output = output_root / ARM_ID
    output.mkdir(parents=True, exist_ok=True)
    sources = verified_source_manifest()
    started = time.time()

    model = ExperimentalSnakeTKANNQS(
        option_id=MODEL_OPTION_ID,
        lattice_size=LATTICE_SIZE,
        units=UNITS,
        seed=SEED,
    )
    hamiltonian = HeisenbergHamiltonian(LATTICE_SIZE)
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
    protocol = experiment_protocol(
        option_config(MODEL_OPTION_ID),
        model.parameter_count,
        sources,
    )
    with (output / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)

    print(
        f"RUN_START arm={ARM_ID} L={LATTICE_SIZE} steps={STEPS} "
        f"samples={TRAIN_SAMPLES} lr={LEARNING_RATE} "
        f"parameters={model.parameter_count} "
        f"connected_batch={protocol['connected_configurations_per_update']} "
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
    write_csv(output / "training.csv", rows)

    checkpoint_dir = output / "checkpoint"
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
    with (output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"RUN_DONE arm={ARM_ID} first={result['first_energy_per_site']:.8f} "
        f"final={result['final_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} "
        f"training_seconds={result['training_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
