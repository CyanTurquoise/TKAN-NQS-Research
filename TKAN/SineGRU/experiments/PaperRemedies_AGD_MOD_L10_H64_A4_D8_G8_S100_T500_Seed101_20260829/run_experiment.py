"""Run one paper-derived SineGRU remedy on one CUDA GPU."""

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
from diagnostics import checkpoint_diagnostics  # noqa: E402
from modulus_nqs import ModulusPeriodicSineGRUNQS  # noqa: E402
from physics import BarePeriodicHeisenbergHamiltonian  # noqa: E402
from protocol import (  # noqa: E402
    AGD_DECAY_STEPS,
    AGD_INITIAL_TEMPERATURE,
    DIAGNOSTIC_SAMPLES,
    DIAGNOSTIC_SEED,
    LATTICE_SIZE,
    LEARNING_RATE,
    PRINT_EVERY,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    experiment_protocol,
)
from train import make_agd_train_step, make_standard_train_step  # noqa: E402


FIELDNAMES = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "gradient_global_norm",
    "temperature",
    "unique_configuration_count",
    "max_occurrence_count",
    "weight_effective_sample_size",
    "max_normalized_weight",
    "weighted_baseline_per_site",
    "learning_rate",
    "step_seconds",
    "cumulative_training_seconds",
)


def source_dependencies():
    paths = {
        "SineGRU/model.py": SINEGRU / "model.py",
        "SineGRU/nqs.py": SINEGRU / "nqs.py",
        "paper_experiment/modulus_nqs.py": PROJECT / "modulus_nqs.py",
        "paper_experiment/physics.py": PROJECT / "physics.py",
        "paper_experiment/train.py": PROJECT / "train.py",
        "paper_experiment/diagnostics.py": PROJECT / "diagnostics.py",
        "paper_experiment/protocol.py": PROJECT / "protocol.py",
        "paper_experiment/run_experiment.py": PROJECT / "run_experiment.py",
    }
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in paths.items()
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
    probe_sum = float(tf.reduce_sum(probe).numpy())
    return cuda_visible_devices, physical_gpus, details, probe.device, probe_sum


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("agd", "modulus"), required=True)
    parser.add_argument("--lattice-size", type=int, default=LATTICE_SIZE)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--samples", type=int, default=TRAIN_SAMPLES)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--agd-initial-temperature",
        type=float,
        default=AGD_INITIAL_TEMPERATURE,
    )
    parser.add_argument(
        "--agd-decay-steps",
        type=int,
        default=AGD_DECAY_STEPS,
    )
    parser.add_argument("--print-every", type=int, default=PRINT_EVERY)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True)
    started_at = datetime.now().astimezone()
    wall_started = time.perf_counter()
    (
        cuda_visible_devices,
        physical_gpus,
        gpu_details,
        gpu_probe_device,
        gpu_probe_sum,
    ) = configure_gpu()
    random.seed(args.seed)
    np.random.seed(args.seed)
    keras.utils.set_random_seed(args.seed)
    model_class = (
        PeriodicSineGRUNQS
        if args.variant == "agd"
        else ModulusPeriodicSineGRUNQS
    )
    model = model_class(
        args.lattice_size,
        use_complex=True,
        h_symmetries=False,
        seed=args.seed,
    )
    preflight_samples = model.sample(2)
    preflight_log_probabilities, preflight_log_amplitudes = model.log_probsamps(
        preflight_samples,
        symmetrize=False,
        parity=False,
    )
    hamiltonian = BarePeriodicHeisenbergHamiltonian(args.lattice_size)
    optimizer = keras.optimizers.Adam(args.learning_rate)
    if args.variant == "agd":
        train_step = make_agd_train_step(
            model,
            hamiltonian,
            optimizer,
            args.samples,
            args.agd_initial_temperature,
            args.agd_decay_steps,
        )
    else:
        train_step = make_standard_train_step(
            model,
            hamiltonian,
            optimizer,
            args.samples,
        )
    protocol = experiment_protocol(
        args.variant,
        args.lattice_size,
        args.samples,
        args.steps,
        args.learning_rate,
        args.seed,
        args.agd_initial_temperature,
        args.agd_decay_steps,
        source_dependencies(),
    )
    protocol.update(
        {
            "started_at": started_at.isoformat(),
            "command": sys.argv,
            "python_version": sys.version.split()[0],
            "tensorflow_version": tf.__version__,
            "keras_version": keras.__version__,
            "cuda_visible_devices": cuda_visible_devices,
            "visible_physical_gpus": [device.name for device in physical_gpus],
            "visible_logical_gpus": [
                device.name for device in tf.config.list_logical_devices("GPU")
            ],
            "gpu_details": gpu_details,
            "gpu_probe_device": gpu_probe_device,
            "gpu_probe_sum": gpu_probe_sum,
            "print_every": args.print_every,
        }
    )
    with (args.output / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)
    print(
        f"RUN_START variant={args.variant} L={args.lattice_size} H=64 A=4 D=8 G=8 "
        f"branches=5 steps={args.steps} samples={args.samples} lr={args.learning_rate} "
        f"seed={args.seed} parameters={model.parameter_count} "
        f"cuda_visible_devices={cuda_visible_devices} gpu_probe={gpu_probe_device}",
        flush=True,
    )
    rows = []
    training_started = time.perf_counter()
    with (args.output / "training.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        handle.flush()
        for step in range(1, args.steps + 1):
            step_started = time.perf_counter()
            (
                loss,
                mean_energy,
                std_energy,
                imaginary_energy,
                mean_log_probability,
                gradient_global_norm,
                temperature,
                unique_configuration_count,
                max_occurrence_count,
                weight_effective_sample_size,
                max_normalized_weight,
                weighted_baseline,
            ) = train_step(tf.constant(step - 1, tf.int32))
            step_seconds = time.perf_counter() - step_started
            row = {
                "step": step,
                "energy_per_site": float(mean_energy.numpy()) / protocol["num_spins"],
                "energy_std_per_site": float(std_energy.numpy()) / protocol["num_spins"],
                "energy_imaginary_per_site": (
                    float(imaginary_energy.numpy()) / protocol["num_spins"]
                ),
                "loss": float(loss.numpy()),
                "mean_log_probability": float(mean_log_probability.numpy()),
                "gradient_global_norm": float(gradient_global_norm.numpy()),
                "temperature": float(temperature.numpy()),
                "unique_configuration_count": int(
                    unique_configuration_count.numpy()
                ),
                "max_occurrence_count": int(max_occurrence_count.numpy()),
                "weight_effective_sample_size": float(
                    weight_effective_sample_size.numpy()
                ),
                "max_normalized_weight": float(max_normalized_weight.numpy()),
                "weighted_baseline_per_site": (
                    float(weighted_baseline.numpy()) / protocol["num_spins"]
                ),
                "learning_rate": float(optimizer.learning_rate.numpy()),
                "step_seconds": step_seconds,
                "cumulative_training_seconds": (
                    time.perf_counter() - training_started
                ),
            }
            rows.append(row)
            writer.writerow(row)
            handle.flush()
            if args.print_every and (step == 1 or step % args.print_every == 0):
                print(
                    f"step={step} E/site={row['energy_per_site']:.8f} "
                    f"entropy={-row['mean_log_probability']:.4f} "
                    f"T={row['temperature']:.3f} unique={row['unique_configuration_count']} "
                    f"grad_norm={row['gradient_global_norm']:.6f} "
                    f"seconds={row['step_seconds']:.3f}",
                    flush=True,
                )
    training_wall_seconds = time.perf_counter() - training_started
    checkpoint_dir = args.output / "checkpoint"
    checkpoint_dir.mkdir()
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer).write(
        str(checkpoint_dir / "model")
    )
    diagnostic_started = time.perf_counter()
    diagnostics = checkpoint_diagnostics(
        model,
        hamiltonian,
        DIAGNOSTIC_SAMPLES,
        DIAGNOSTIC_SEED,
    )
    diagnostic_seconds = time.perf_counter() - diagnostic_started
    with (args.output / "checkpoint_diagnostics.json").open("x") as handle:
        json.dump(diagnostics, handle, indent=2)
    energies = np.asarray([row["energy_per_site"] for row in rows], np.float64)
    seconds = np.asarray([row["step_seconds"] for row in rows], np.float64)
    unique_counts = np.asarray(
        [row["unique_configuration_count"] for row in rows],
        np.float64,
    )
    result = {
        **protocol,
        "parameter_count": model.parameter_count,
        "training_rows": len(rows),
        "preflight_sample_shape": list(preflight_samples.shape),
        "preflight_log_probability_shape": list(preflight_log_probabilities.shape),
        "preflight_log_amplitude_shape": list(preflight_log_amplitudes.shape),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "last_50_mean_unique_configurations": float(
            np.mean(unique_counts[-50:])
        ),
        "final_minus_first_energy_per_site": float(energies[-1] - energies[0]),
        "training_seconds": float(np.sum(seconds)),
        "training_wall_seconds": float(training_wall_seconds),
        "setup_seconds": float(training_started - wall_started),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "post_trace_steps_per_second": float(1.0 / np.mean(seconds[1:])),
        "diagnostic_seconds": float(diagnostic_seconds),
        "checkpoint_diagnostics": diagnostics,
        "wall_seconds": float(time.perf_counter() - wall_started),
        "finished_at": datetime.now().astimezone().isoformat(),
        "checkpoint": checkpoint,
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
    }
    with (args.output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)
    print(
        f"RUN_DONE variant={args.variant} final={result['final_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f}@{result['best_energy_step']} "
        f"last10={result['last_10_mean_energy_per_site']:.8f} "
        f"diag_E={diagnostics['energy_per_site']:.8f} "
        f"training_seconds={result['training_seconds']:.3f} "
        f"wall_seconds={result['wall_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
