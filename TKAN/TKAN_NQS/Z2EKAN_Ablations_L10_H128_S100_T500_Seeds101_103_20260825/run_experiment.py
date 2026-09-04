"""Run one fresh arm and seed from the locked ablation protocol."""

import argparse
import csv
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from ablation_model import AblationZ2TKANNQS
from physics import HeisenbergHamiltonian
from protocol import (
    ARM_IDS,
    EXPECTED_PARAMETER_COUNTS,
    J1,
    LATTICE_SIZE,
    LEARNING_RATE,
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
REPOSITORY_ROOT = PROJECT.parents[2]
ORIGINAL_TKAN_ROOT = REPOSITORY_ROOT / "TKAN" / "OriginalModel"
ORIGINAL_NQS_SOURCE = (
    REPOSITORY_ROOT / "TKAN" / "TKAN_NQS" / "OneDSnakeTKAN" / "model.py"
)
RESULTS_ROOT = PROJECT / "results" / RESULT_SET_ID


def load_locked_original_class():
    sys.path.insert(0, str(ORIGINAL_TKAN_ROOT))
    spec = importlib.util.spec_from_file_location(
        "locked_original_bspline_nqs",
        ORIGINAL_NQS_SOURCE,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SnakeTKANNQS


def build_model(arm_id, seed, lattice_size=LATTICE_SIZE, units=UNITS):
    if arm_id == "original_bspline_1branch":
        original_class = load_locked_original_class()
        return original_class(
            lattice_size=lattice_size,
            units=units,
            sub_kan_input_dim=2,
            sub_kan_output_dim=2,
            seed=seed,
        )
    return AblationZ2TKANNQS(
        arm_id=arm_id,
        lattice_size=lattice_size,
        units=units,
        seed=seed,
    )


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


def runtime_environment():
    return {
        "python": sys.version.split()[0],
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "physical_gpus": [
            device.name for device in tf.config.list_physical_devices("GPU")
        ],
        "logical_gpus": [
            device.name for device in tf.config.list_logical_devices("GPU")
        ],
    }


def first_step_diagnostics(row):
    keys = (
        "energy_per_site",
        "energy_std_per_site",
        "energy_imaginary_per_site",
        "loss",
        "mean_log_probability",
        "mean_abs_centered_local_energy_per_site",
        "raw_gradient_l2",
        "clipped_gradient_l2",
        "gradient_max_abs",
        "parameter_update_l2",
        "sample_mean_spin",
        "sample_mean_abs_magnetization",
        "step_seconds",
    )
    return {key: row[key] for key in keys}


def run(arm_id, seed):
    source_dependencies = verified_source_manifest()
    output = RESULTS_ROOT / arm_id / f"seed_{seed}"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()

    with (output / "run.jsonl").open("x") as log_handle:
        wall_started = time.perf_counter()
        random.seed(seed)
        np.random.seed(seed)
        tf.keras.utils.set_random_seed(seed)
        environment = runtime_environment()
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
            runtime_environment=environment,
        )

        model = build_model(arm_id, seed)
        hamiltonian = HeisenbergHamiltonian(LATTICE_SIZE, coupling=J1)
        optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
        parameter_count = model.parameter_count
        effective_parameter_count = (
            parameter_count
            if arm_id == "original_bspline_1branch"
            else model.effective_parameter_count
        )
        assert parameter_count == EXPECTED_PARAMETER_COUNTS[arm_id]["raw"]
        assert (
            effective_parameter_count
            == EXPECTED_PARAMETER_COUNTS[arm_id]["effective"]
        )
        protocol = experiment_protocol(
            arm_id=arm_id,
            seed=seed,
            model_class=type(model).__name__,
            parameter_count=parameter_count,
            effective_parameter_count=effective_parameter_count,
            source_dependencies=source_dependencies,
        )
        protocol["runtime_environment"] = environment
        with (output / "protocol.json").open("x") as handle:
            json.dump(protocol, handle, indent=2, sort_keys=True)

        rows = train_steps(
            model=model,
            hamiltonian=hamiltonian,
            optimizer=optimizer,
            steps=STEPS,
            samples_per_step=TRAIN_SAMPLES,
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
            "first_step_diagnostics": first_step_diagnostics(rows[0]),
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
