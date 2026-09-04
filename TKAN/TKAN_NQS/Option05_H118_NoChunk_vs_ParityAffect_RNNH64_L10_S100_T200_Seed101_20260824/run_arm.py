"""Run one arm of the isolated H118-TKAN versus H64-RNN comparison."""

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
TKAN_SOURCE = PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
FULL_BATCH_SOURCE = PROJECT.parent / "Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822"
sys.path.insert(1, str(TKAN_SOURCE))
sys.path.insert(2, str(WORKSPACE))

from model import ExperimentalSnakeTKANNQS, option_config  # noqa: E402
from parityAffect.model import PeriodicRNN  # noqa: E402
from protocol import (  # noqa: E402
    ARMS,
    LATTICE_SIZE,
    LEARNING_RATE,
    PRINT_EVERY,
    RNN_UNITS,
    SEED,
    STEPS,
    TKAN_OPTION_ID,
    TKAN_UNITS,
    TRAIN_SAMPLES,
    experiment_protocol,
)
from verify_sources import verified_source_manifest  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


full_batch_train = load_module("matched_full_batch_train", FULL_BATCH_SOURCE / "train.py")
full_batch_physics = load_module("matched_full_batch_physics", FULL_BATCH_SOURCE / "physics.py")


def build_model(arm, lattice_size=LATTICE_SIZE):
    if arm == "tkan_h118":
        model = ExperimentalSnakeTKANNQS(
            option_id=TKAN_OPTION_ID,
            lattice_size=lattice_size,
            units=TKAN_UNITS,
            seed=SEED,
        )
        config = dict(option_config(TKAN_OPTION_ID))
        config["units"] = TKAN_UNITS
        config["label"] = "Option 5 H118"
        return model, config

    model = PeriodicRNN(
        lattice_size,
        arm="baseline",
        units=RNN_UNITS,
        seed=SEED,
    )
    config = {
        "name": "parityaffect_periodic_rnn_baseline",
        "units": RNN_UNITS,
        "arm": "baseline",
        "adapter": False,
        "label": "parityAffect RNN H64",
    }
    return model, config


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    output = args.output_root / args.arm
    output.mkdir(parents=True, exist_ok=True)
    sources = verified_source_manifest()
    started = time.time()

    model, model_config = build_model(args.arm)
    hamiltonian = full_batch_physics.HeisenbergHamiltonian(LATTICE_SIZE)
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
    protocol = experiment_protocol(
        args.arm,
        model_config,
        model.parameter_count,
        sources,
    )
    with (output / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)

    print(
        f"RUN_START arm={args.arm} L={LATTICE_SIZE} steps={STEPS} "
        f"samples={TRAIN_SAMPLES} lr={LEARNING_RATE} "
        f"parameters={model.parameter_count} "
        f"connected_batch={protocol['connected_configurations_per_update']} "
        f"gpus={tf.config.list_physical_devices('GPU')}",
        flush=True,
    )
    rows = full_batch_train.train_steps(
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
    seconds = np.asarray([row["step_seconds"] for row in rows])
    result = {
        **protocol,
        "training_rows": len(rows),
        "first_energy_per_site": rows[0]["energy_per_site"],
        "final_energy_per_site": rows[-1]["energy_per_site"],
        "best_energy_per_site": float(np.min(energies)),
        "trailing_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "trailing_10_sd_across_rows": float(np.std(energies[-10:], ddof=0)),
        "final_minus_first_energy_per_site": float(energies[-1] - energies[0]),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "training_seconds": float(np.sum(seconds)),
        "wall_seconds": time.time() - started,
        "checkpoint": checkpoint,
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
    }
    with (output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"RUN_DONE arm={args.arm} final={result['final_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} "
        f"tail10={result['trailing_10_mean_energy_per_site']:.8f} "
        f"training_seconds={result['training_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
