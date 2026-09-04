"""Run one native-KAN or matched-MLP one-branch TKAN_NQS arm."""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
PACKAGE_ROOT = PROJECT.parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PACKAGE_ROOT))

from model import (  # noqa: E402
    ARMS,
    KAN_ARM,
    MLP_ARM,
    branch_initialization_record,
    build_model,
    pair_shared_initialization,
)
from physics import BarePeriodicHeisenbergHamiltonian  # noqa: E402
from protocol import (  # noqa: E402
    EVALUATION_SAMPLES,
    EVALUATION_SEED,
    EXPECTED_BRANCH_TRAINABLES,
    EXPECTED_PARAMETER_COUNT,
    LATTICE_SIZE,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    experiment_protocol,
)
from train import make_train_step  # noqa: E402


FIELDNAMES = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "diagonal_energy_per_site",
    "off_diagonal_energy_per_site",
    "off_diagonal_energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "gradient_global_norm",
    "learning_rate",
    "step_seconds",
    "cumulative_training_seconds",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_dependencies():
    paths = {
        "TKAN_NQS/OneDSnakeTKAN/model.py": PACKAGE_ROOT
        / "TKAN_NQS"
        / "OneDSnakeTKAN"
        / "model.py",
        "OriginalModel/tkan/tkan.py": PACKAGE_ROOT
        / "OriginalModel"
        / "tkan"
        / "tkan.py",
        "experiment/model.py": PROJECT / "model.py",
        "experiment/physics.py": PROJECT / "physics.py",
        "experiment/train.py": PROJECT / "train.py",
        "experiment/protocol.py": PROJECT / "protocol.py",
        "experiment/run_experiment.py": PROJECT / "run_experiment.py",
        "experiment/evaluate_checkpoint.py": PROJECT / "evaluate_checkpoint.py",
        "experiment/analyze_results.py": PROJECT / "analyze_results.py",
    }
    return {name: file_sha256(path) for name, path in paths.items()}


def configure_gpu():
    cuda_visible_devices = os.environ["CUDA_VISIBLE_DEVICES"]
    physical_gpus = tf.config.list_physical_devices("GPU")
    gpu = physical_gpus[0]
    tf.config.experimental.set_memory_growth(gpu, True)
    details = tf.config.experimental.get_device_details(gpu)
    details = {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in details.items()
    }
    with tf.device("/GPU:0"):
        probe = tf.matmul(tf.ones((512, 512)), tf.ones((512, 512)))
    return {
        "cuda_visible_devices": cuda_visible_devices,
        "visible_physical_gpus": [device.name for device in physical_gpus],
        "visible_logical_gpus": [
            device.name for device in tf.config.list_logical_devices("GPU")
        ],
        "gpu_details": details,
        "gpu_probe_device": probe.device,
        "gpu_probe_sum": float(tf.reduce_sum(probe).numpy()),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--print-every", type=int, default=10)
    return parser.parse_args()


def tail_mean(rows, field, count):
    return float(np.mean([row[field] for row in rows[-count:]]))


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    wall_started = time.perf_counter()
    started_at = datetime.now().astimezone()
    gpu_metadata = configure_gpu()

    random.seed(SEED)
    np.random.seed(SEED)
    keras.utils.set_random_seed(SEED)
    kan_model = build_model(KAN_ARM, LATTICE_SIZE, SEED)
    keras.utils.set_random_seed(SEED)
    mlp_model = build_model(MLP_ARM, LATTICE_SIZE, SEED)
    shared_record = pair_shared_initialization(mlp_model, kan_model)
    branch_record = branch_initialization_record(mlp_model, kan_model)
    model = kan_model if args.arm == KAN_ARM else mlp_model
    initialization = {
        "arm": args.arm,
        "all_shared_tensors_bitwise_equal": all(
            item["max_abs_error"] == 0.0 for item in shared_record.values()
        ),
        "shared_tensors": shared_record,
        "branch_comparison": branch_record,
    }
    if model.parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_PARAMETER_COUNT} parameters, "
            f"found {model.parameter_count}"
        )
    active_branch = model.cell.tkan_sub_layers[0]
    active_branch_parameters = sum(
        int(np.prod(variable.shape)) for variable in active_branch.trainable_variables
    )
    if active_branch_parameters != EXPECTED_BRANCH_TRAINABLES:
        raise RuntimeError("active branch parameter count changed")
    (args.output / "initialization.json").write_text(
        json.dumps(initialization, indent=2) + "\n"
    )

    preflight_samples = model.sample(2)
    preflight_log_probabilities, preflight_log_amplitudes = model.log_probsamps(
        preflight_samples
    )
    hamiltonian = BarePeriodicHeisenbergHamiltonian(LATTICE_SIZE)
    optimizer = keras.optimizers.Adam(LEARNING_RATE)
    train_step = make_train_step(model, hamiltonian, optimizer, TRAIN_SAMPLES)
    protocol = experiment_protocol(
        args.arm,
        source_dependencies(),
        {
            "all_shared_tensors_bitwise_equal": initialization[
                "all_shared_tensors_bitwise_equal"
            ],
            "shared_tensor_groups": len(shared_record),
            **branch_record,
        },
    )
    protocol.update(
        {
            "started_at": started_at.isoformat(),
            "command": sys.argv,
            "python_version": sys.version.split()[0],
            "tensorflow_version": tf.__version__,
            "keras_version": keras.__version__,
            "print_every": args.print_every,
            **gpu_metadata,
        }
    )
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n"
    )
    print(
        f"RUN_START arm={args.arm} model={protocol['model']} L={LATTICE_SIZE} "
        f"H=128 branch=2to2 steps={STEPS} samples={TRAIN_SAMPLES} "
        f"lr={LEARNING_RATE} seed={SEED} parameters={model.parameter_count} "
        f"branch_parameters={active_branch_parameters} chunking=false "
        f"clipping=false gpu={gpu_metadata['gpu_probe_device']}",
        flush=True,
    )

    rows = []
    training_started = time.perf_counter()
    with (args.output / "training.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        handle.flush()
        for step in range(1, STEPS + 1):
            step_started = time.perf_counter()
            (
                loss,
                energy,
                energy_std,
                energy_imaginary,
                diagonal,
                off_diagonal,
                off_diagonal_imaginary,
                mean_log_probability,
                gradient_global_norm,
            ) = train_step()
            step_seconds = time.perf_counter() - step_started
            row = {
                "step": step,
                "energy_per_site": float(energy.numpy()) / protocol["num_spins"],
                "energy_std_per_site": float(energy_std.numpy())
                / protocol["num_spins"],
                "energy_imaginary_per_site": float(energy_imaginary.numpy())
                / protocol["num_spins"],
                "diagonal_energy_per_site": float(diagonal.numpy())
                / protocol["num_spins"],
                "off_diagonal_energy_per_site": float(off_diagonal.numpy())
                / protocol["num_spins"],
                "off_diagonal_energy_imaginary_per_site": float(
                    off_diagonal_imaginary.numpy()
                )
                / protocol["num_spins"],
                "loss": float(loss.numpy()),
                "mean_log_probability": float(mean_log_probability.numpy()),
                "gradient_global_norm": float(gradient_global_norm.numpy()),
                "learning_rate": float(optimizer.learning_rate.numpy()),
                "step_seconds": step_seconds,
                "cumulative_training_seconds": time.perf_counter()
                - training_started,
            }
            if not np.all(np.isfinite(list(row.values()))):
                raise RuntimeError(f"non-finite training row at step {step}")
            rows.append(row)
            writer.writerow(row)
            handle.flush()
            if step == 1 or step % args.print_every == 0:
                print(
                    f"arm={args.arm} step={step} E/site={row['energy_per_site']:.8f} "
                    f"Ediag/site={row['diagonal_energy_per_site']:.8f} "
                    f"Eoff/site={row['off_diagonal_energy_per_site']:.8f} "
                    f"loss={row['loss']:.6f} "
                    f"grad={row['gradient_global_norm']:.6f} "
                    f"seconds={row['step_seconds']:.3f}",
                    flush=True,
                )

    checkpoint_dir = args.output / "checkpoint"
    checkpoint_dir.mkdir()
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer).write(
        str(checkpoint_dir / "model")
    )
    energies = np.asarray([row["energy_per_site"] for row in rows], np.float64)
    seconds = np.asarray([row["step_seconds"] for row in rows], np.float64)
    result = {
        **protocol,
        "parameter_count": model.parameter_count,
        "active_branch_trainables": active_branch_parameters,
        "active_branch_nontrainables": sum(
            int(np.prod(variable.shape))
            for variable in active_branch.non_trainable_variables
        ),
        "training_rows": len(rows),
        "preflight_sample_shape": list(preflight_samples.shape),
        "preflight_log_probability_shape": list(preflight_log_probabilities.shape),
        "preflight_log_amplitude_shape": list(preflight_log_amplitudes.shape),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "last_10_mean_energy_per_site": tail_mean(rows, "energy_per_site", 10),
        "last_50_mean_energy_per_site": tail_mean(rows, "energy_per_site", 50),
        "last_10_diagonal_energy_per_site": tail_mean(
            rows, "diagonal_energy_per_site", 10
        ),
        "last_10_off_diagonal_energy_per_site": tail_mean(
            rows, "off_diagonal_energy_per_site", 10
        ),
        "last_50_diagonal_energy_per_site": tail_mean(
            rows, "diagonal_energy_per_site", 50
        ),
        "last_50_off_diagonal_energy_per_site": tail_mean(
            rows, "off_diagonal_energy_per_site", 50
        ),
        "recorded_step_seconds": float(np.sum(seconds)),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "checkpoint": checkpoint,
        "evaluation_pending": True,
        "evaluation_samples": EVALUATION_SAMPLES,
        "evaluation_seed": EVALUATION_SEED,
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
        "wall_seconds": float(time.perf_counter() - wall_started),
        "finished_at": datetime.now().astimezone().isoformat(),
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"RUN_DONE arm={args.arm} first={result['first_energy_per_site']:.8f} "
        f"final={result['final_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f}@{result['best_energy_step']} "
        f"last10={result['last_10_mean_energy_per_site']:.8f} "
        f"last10_diag={result['last_10_diagonal_energy_per_site']:.8f} "
        f"last10_off={result['last_10_off_diagonal_energy_per_site']:.8f} "
        f"seconds={result['recorded_step_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
