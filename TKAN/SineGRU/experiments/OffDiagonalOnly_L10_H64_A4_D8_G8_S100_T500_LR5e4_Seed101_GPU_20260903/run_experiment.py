"""Run the minimum-delta SineGRU off-diagonal-only experiment."""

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
SINEGRU = PROJECT.parents[1]
sys.path.insert(0, str(SINEGRU.parent))

from SineGRU import PeriodicSineGRUNQS  # noqa: E402
from physics import BarePeriodicOffDiagonalHamiltonian  # noqa: E402
from protocol import (  # noqa: E402
    EVALUATION_SAMPLES,
    EVALUATION_SEED,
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
    "training_offdiagonal_energy_per_site",
    "training_offdiagonal_std_per_site",
    "training_offdiagonal_imaginary_per_site",
    "sampled_diagonal_energy_per_site",
    "sampled_full_energy_per_site",
    "sampled_full_energy_imaginary_per_site",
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
        "SineGRU/model.py": SINEGRU / "model.py",
        "SineGRU/nqs.py": SINEGRU / "nqs.py",
        "experiment/physics.py": PROJECT / "physics.py",
        "experiment/train.py": PROJECT / "train.py",
        "experiment/protocol.py": PROJECT / "protocol.py",
        "experiment/run_experiment.py": PROJECT / "run_experiment.py",
        "experiment/evaluate_checkpoint.py": PROJECT / "evaluate_checkpoint.py",
        "experiment/analyze_results.py": PROJECT / "analyze_results.py",
    }
    return {name: file_sha256(path) for name, path in paths.items()}


def tensor_sha256(value):
    array = np.ascontiguousarray(value.numpy())
    return hashlib.sha256(array.tobytes()).hexdigest()


def initialization_record(model):
    return {
        variable.path: {
            "shape": list(variable.shape),
            "sha256": tensor_sha256(variable),
        }
        for variable in model.trainable_variables
    }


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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--print-every", type=int, default=10)
    return parser.parse_args()


def tail_mean(rows, field, count):
    values = np.asarray([row[field] for row in rows], np.float64)
    return float(np.mean(values[-count:]))


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    wall_started = time.perf_counter()
    started_at = datetime.now().astimezone()
    gpu_metadata = configure_gpu()

    random.seed(SEED)
    np.random.seed(SEED)
    keras.utils.set_random_seed(SEED)
    model = PeriodicSineGRUNQS(
        LATTICE_SIZE,
        use_complex=True,
        h_symmetries=False,
        seed=SEED,
    )
    if model.parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_PARAMETER_COUNT} parameters, "
            f"found {model.parameter_count}"
        )
    (args.output / "initialization.json").write_text(
        json.dumps(initialization_record(model), indent=2) + "\n"
    )

    preflight_samples = model.sample(2)
    preflight_log_probabilities, preflight_log_amplitudes = model.log_probsamps(
        preflight_samples,
        symmetrize=False,
        parity=False,
    )
    hamiltonian = BarePeriodicOffDiagonalHamiltonian(LATTICE_SIZE)
    optimizer = keras.optimizers.Adam(LEARNING_RATE)
    train_step = make_train_step(model, hamiltonian, optimizer, TRAIN_SAMPLES)

    protocol = experiment_protocol(source_dependencies())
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
        f"RUN_START objective=offdiagonal_only L={LATTICE_SIZE} H=64 "
        f"A=4 D=8 G=8 branches=5 steps={STEPS} samples={TRAIN_SAMPLES} "
        f"lr={LEARNING_RATE} seed={SEED} parameters={model.parameter_count} "
        f"gpu={gpu_metadata['gpu_probe_device']}",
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
                off_diagonal_mean,
                off_diagonal_std,
                off_diagonal_imaginary,
                diagonal_mean,
                full_mean,
                full_imaginary,
                mean_log_probability,
                gradient_global_norm,
            ) = train_step()
            step_seconds = time.perf_counter() - step_started
            row = {
                "step": step,
                "training_offdiagonal_energy_per_site": (
                    float(off_diagonal_mean.numpy()) / protocol["num_spins"]
                ),
                "training_offdiagonal_std_per_site": (
                    float(off_diagonal_std.numpy()) / protocol["num_spins"]
                ),
                "training_offdiagonal_imaginary_per_site": (
                    float(off_diagonal_imaginary.numpy()) / protocol["num_spins"]
                ),
                "sampled_diagonal_energy_per_site": (
                    float(diagonal_mean.numpy()) / protocol["num_spins"]
                ),
                "sampled_full_energy_per_site": (
                    float(full_mean.numpy()) / protocol["num_spins"]
                ),
                "sampled_full_energy_imaginary_per_site": (
                    float(full_imaginary.numpy()) / protocol["num_spins"]
                ),
                "loss": float(loss.numpy()),
                "mean_log_probability": float(mean_log_probability.numpy()),
                "gradient_global_norm": float(gradient_global_norm.numpy()),
                "learning_rate": float(optimizer.learning_rate.numpy()),
                "step_seconds": step_seconds,
                "cumulative_training_seconds": (
                    time.perf_counter() - training_started
                ),
            }
            if not np.all(np.isfinite(list(row.values()))):
                raise RuntimeError(f"non-finite training row at step {step}")
            rows.append(row)
            writer.writerow(row)
            handle.flush()
            if step == 1 or step % args.print_every == 0:
                print(
                    f"step={step} "
                    f"Eoff/site={row['training_offdiagonal_energy_per_site']:.8f} "
                    f"Ediag/site={row['sampled_diagonal_energy_per_site']:.8f} "
                    f"Efull/site={row['sampled_full_energy_per_site']:.8f} "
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
    seconds = np.asarray([row["step_seconds"] for row in rows], np.float64)
    off_values = np.asarray(
        [row["training_offdiagonal_energy_per_site"] for row in rows],
        np.float64,
    )
    result = {
        **protocol,
        "parameter_count": model.parameter_count,
        "training_rows": len(rows),
        "preflight_sample_shape": list(preflight_samples.shape),
        "preflight_log_probability_shape": list(preflight_log_probabilities.shape),
        "preflight_log_amplitude_shape": list(preflight_log_amplitudes.shape),
        "first_training_offdiagonal_energy_per_site": float(off_values[0]),
        "final_training_offdiagonal_energy_per_site": float(off_values[-1]),
        "best_training_offdiagonal_energy_per_site": float(np.min(off_values)),
        "best_training_offdiagonal_step": int(np.argmin(off_values) + 1),
        "last_10_training_offdiagonal_energy_per_site": tail_mean(
            rows, "training_offdiagonal_energy_per_site", 10
        ),
        "last_50_training_offdiagonal_energy_per_site": tail_mean(
            rows, "training_offdiagonal_energy_per_site", 50
        ),
        "first_sampled_full_energy_per_site": rows[0][
            "sampled_full_energy_per_site"
        ],
        "final_sampled_full_energy_per_site": rows[-1][
            "sampled_full_energy_per_site"
        ],
        "last_10_sampled_full_energy_per_site": tail_mean(
            rows, "sampled_full_energy_per_site", 10
        ),
        "last_50_sampled_full_energy_per_site": tail_mean(
            rows, "sampled_full_energy_per_site", 50
        ),
        "last_10_sampled_diagonal_energy_per_site": tail_mean(
            rows, "sampled_diagonal_energy_per_site", 10
        ),
        "last_50_sampled_diagonal_energy_per_site": tail_mean(
            rows, "sampled_diagonal_energy_per_site", 50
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
        f"RUN_DONE first_Eoff={result['first_training_offdiagonal_energy_per_site']:.8f} "
        f"final_Eoff={result['final_training_offdiagonal_energy_per_site']:.8f} "
        f"best_Eoff={result['best_training_offdiagonal_energy_per_site']:.8f}@"
        f"{result['best_training_offdiagonal_step']} "
        f"last10_Eoff={result['last_10_training_offdiagonal_energy_per_site']:.8f} "
        f"last10_Efull={result['last_10_sampled_full_energy_per_site']:.8f} "
        f"seconds={result['recorded_step_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
