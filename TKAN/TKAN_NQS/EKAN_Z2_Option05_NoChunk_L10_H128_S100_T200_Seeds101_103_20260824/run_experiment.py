"""Run one fresh arm/seed process from the locked comparison protocol."""

import argparse
import csv
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from model import DropInZ2EKANTKANNQS, FullyZ2EquivariantEKANTKANNQS
from physics import HeisenbergHamiltonian
from protocol import (
    ARM_CONFIGS,
    ARM_IDS,
    EXPECTED_PARAMETER_COUNTS,
    J1,
    LATTICE_SIZE,
    LEARNING_RATE,
    MODEL_OPTION_ID,
    RESULT_SET_ID,
    SEEDS,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from train import best_energy, train_steps
from verify_sources import verified_source_manifest


PROJECT = Path(__file__).resolve().parent
SOURCE_EXPERIMENT = (
    PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
)
RESULTS_ROOT = PROJECT / "results" / RESULT_SET_ID


def load_locked_option05_class():
    sys.path.insert(1, str(SOURCE_EXPERIMENT))
    spec = importlib.util.spec_from_file_location(
        "locked_option05_model",
        SOURCE_EXPERIMENT / "model.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ExperimentalSnakeTKANNQS


def build_model(arm_id, seed):
    if arm_id == "baseline_option05":
        baseline_class = load_locked_option05_class()
        return baseline_class(
            lattice_size=LATTICE_SIZE,
            option_id=MODEL_OPTION_ID,
            units=UNITS,
            seed=seed,
        )
    if arm_id == "dropin_z2_ekan":
        return DropInZ2EKANTKANNQS(
            lattice_size=LATTICE_SIZE,
            units=UNITS,
            seed=seed,
        )
    if arm_id == "full_z2_ekan":
        return FullyZ2EquivariantEKANTKANNQS(
            lattice_size=LATTICE_SIZE,
            units=UNITS,
            seed=seed,
        )
    raise KeyError(arm_id)


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def emit(log_handle, event, **fields):
    line = json.dumps({"event": event, **fields}, sort_keys=True)
    print(line, flush=True)
    log_handle.write(line + "\n")
    log_handle.flush()


def run(arm_id, seed):
    source_dependencies = verified_source_manifest()
    output = RESULTS_ROOT / arm_id / f"seed_{seed}"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()

    with (output / "run.log").open("x") as log_handle:
        wall_started = time.perf_counter()
        random.seed(seed)
        np.random.seed(seed)
        tf.keras.utils.set_random_seed(seed)
        emit(
            log_handle,
            "run_start",
            arm_id=arm_id,
            seed=seed,
            lattice_size=LATTICE_SIZE,
            units=UNITS,
            samples_per_step=TRAIN_SAMPLES,
            steps=STEPS,
            learning_rate=LEARNING_RATE,
            physical_gpus=[
                device.name for device in tf.config.list_physical_devices("GPU")
            ],
        )

        model = build_model(arm_id, seed)
        hamiltonian = HeisenbergHamiltonian(LATTICE_SIZE, coupling=J1)
        optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
        effective_parameter_count = (
            model.parameter_count
            if arm_id == "baseline_option05"
            else model.effective_parameter_count
        )
        assert model.parameter_count == EXPECTED_PARAMETER_COUNTS[arm_id]["raw"]
        assert (
            effective_parameter_count
            == EXPECTED_PARAMETER_COUNTS[arm_id]["effective"]
        )
        protocol = experiment_protocol(
            arm_id=arm_id,
            seed=seed,
            model_class=type(model).__name__,
            parameter_count=model.parameter_count,
            effective_parameter_count=effective_parameter_count,
            source_dependencies=source_dependencies,
        )
        with (output / "protocol.json").open("x") as handle:
            json.dump(protocol, handle, indent=2, sort_keys=True)

        grid_update_steps = ARM_CONFIGS[arm_id]["grid_update_steps"]
        update_grids = (
            model.update_grids_from_samples if grid_update_steps else None
        )
        rows = train_steps(
            model=model,
            hamiltonian=hamiltonian,
            optimizer=optimizer,
            steps=STEPS,
            samples_per_step=TRAIN_SAMPLES,
            grid_update_steps=grid_update_steps,
            update_grids=update_grids,
            report=lambda row: emit(
                log_handle,
                "training_step",
                arm_id=arm_id,
                seed=seed,
                **row,
            ),
        )
        write_csv(output / "training.csv", rows)

        checkpoint_dir = output / "checkpoint"
        checkpoint_dir.mkdir()
        checkpoint = tf.train.Checkpoint(
            model=model,
            optimizer=optimizer,
        ).write(str(checkpoint_dir / "model"))
        energies = np.asarray(
            [row["energy_per_site"] for row in rows],
            dtype=np.float64,
        )
        result = {
            **protocol,
            "training_rows": len(rows),
            "first_energy_per_site": rows[0]["energy_per_site"],
            "final_energy_per_site": rows[-1]["energy_per_site"],
            "best_energy_per_site": best_energy(rows),
            "trailing_10_mean_energy_per_site": float(
                np.mean(energies[-10:])
            ),
            "final_minus_first_energy_per_site": (
                rows[-1]["energy_per_site"] - rows[0]["energy_per_site"]
            ),
            "first_step_seconds": rows[0]["step_seconds"],
            "post_trace_mean_step_seconds": float(
                np.mean([row["step_seconds"] for row in rows[1:]])
            ),
            "grid_update_seconds": float(
                np.sum([row["grid_update_seconds"] for row in rows])
            ),
            "grid_updates_completed": int(
                np.sum([row["grid_updated"] for row in rows])
            ),
            "training_seconds": float(
                np.sum([row["step_seconds"] for row in rows])
            ),
            "wall_seconds": time.perf_counter() - wall_started,
            "checkpoint": str(Path(checkpoint).relative_to(PROJECT)),
            "trainable_variable_devices": sorted(
                {variable.value.device for variable in model.trainable_variables}
            ),
        }
        with (output / "result.json").open("x") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)

        emit(
            log_handle,
            "run_done",
            arm_id=arm_id,
            seed=seed,
            trailing_10_mean_energy_per_site=result[
                "trailing_10_mean_energy_per_site"
            ],
            final_energy_per_site=result["final_energy_per_site"],
            best_energy_per_site=result["best_energy_per_site"],
            training_seconds=result["training_seconds"],
            grid_updates_completed=result["grid_updates_completed"],
        )
    return output


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARM_IDS, required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    output = run(args.arm, args.seed)
    print(output)


if __name__ == "__main__":
    main()
