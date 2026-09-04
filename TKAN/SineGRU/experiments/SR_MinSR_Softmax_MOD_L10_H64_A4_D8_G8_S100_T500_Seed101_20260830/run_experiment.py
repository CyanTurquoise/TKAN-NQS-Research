"""Run one SR/MinSR and softmax/modulus SineGRU arm on one CUDA GPU."""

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
from natural_gradient import make_natural_gradient_step  # noqa: E402
from physics import BarePeriodicHeisenbergHamiltonian  # noqa: E402
from protocol import (  # noqa: E402
    CG_MAX_ITERATIONS,
    CG_RELATIVE_TOLERANCE,
    DAMPING,
    DIAGNOSTIC_SAMPLES,
    DIAGNOSTIC_SEED,
    EXPECTED_PARAMETER_COUNT,
    LEARNING_RATE,
    PRINT_EVERY,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    VARIANTS,
    experiment_protocol,
)


FIELDNAMES = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "mean_log_probability",
    "force_norm",
    "natural_gradient_norm",
    "parameter_update_norm",
    "fubini_study_step_norm",
    "solver_iterations",
    "solver_residual_norm",
    "learning_rate",
    "damping",
    "step_seconds",
    "cumulative_training_seconds",
)


def source_dependencies():
    paths = {
        "SineGRU/model.py": SINEGRU / "model.py",
        "SineGRU/nqs.py": SINEGRU / "nqs.py",
        "experiment/modulus_nqs.py": PROJECT / "modulus_nqs.py",
        "experiment/physics.py": PROJECT / "physics.py",
        "experiment/natural_gradient.py": PROJECT / "natural_gradient.py",
        "experiment/diagnostics.py": PROJECT / "diagnostics.py",
        "experiment/protocol.py": PROJECT / "protocol.py",
        "experiment/run_experiment.py": PROJECT / "run_experiment.py",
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
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--samples", type=int, default=TRAIN_SAMPLES)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--damping", type=float, default=DAMPING)
    parser.add_argument("--seed", type=int, default=SEED)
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
    output_name, method = args.variant.split("_")
    model_class = (
        PeriodicSineGRUNQS
        if output_name == "softmax"
        else ModulusPeriodicSineGRUNQS
    )
    model = model_class(
        10,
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
    hamiltonian = BarePeriodicHeisenbergHamiltonian(10)
    train_step = make_natural_gradient_step(
        model,
        hamiltonian,
        method,
        args.samples,
        args.learning_rate,
        args.damping,
        CG_MAX_ITERATIONS,
        CG_RELATIVE_TOLERANCE,
    )
    protocol = experiment_protocol(args.variant, source_dependencies())
    protocol.update(
        {
            "steps": args.steps,
            "samples_per_step": args.samples,
            "learning_rate": args.learning_rate,
            "damping": args.damping,
            "seed": args.seed,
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
        f"RUN_START variant={args.variant} L=10 H=64 A=4 D=8 G=8 "
        f"steps={args.steps} samples={args.samples} lr={args.learning_rate} "
        f"damping={args.damping} seed={args.seed} parameters={model.parameter_count} "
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
                mean_energy,
                std_energy,
                imaginary_energy,
                mean_log_probability,
                force_norm,
                natural_gradient_norm,
                parameter_update_norm,
                fubini_study_step_norm,
                solver_iterations,
                solver_residual_norm,
            ) = train_step()
            step_seconds = time.perf_counter() - step_started
            row = {
                "step": step,
                "energy_per_site": float(mean_energy.numpy()) / protocol["num_spins"],
                "energy_std_per_site": float(std_energy.numpy()) / protocol["num_spins"],
                "energy_imaginary_per_site": (
                    float(imaginary_energy.numpy()) / protocol["num_spins"]
                ),
                "mean_log_probability": float(mean_log_probability.numpy()),
                "force_norm": float(force_norm.numpy()),
                "natural_gradient_norm": float(natural_gradient_norm.numpy()),
                "parameter_update_norm": float(parameter_update_norm.numpy()),
                "fubini_study_step_norm": float(fubini_study_step_norm.numpy()),
                "solver_iterations": int(solver_iterations.numpy()),
                "solver_residual_norm": float(solver_residual_norm.numpy()),
                "learning_rate": args.learning_rate,
                "damping": args.damping,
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
                    f"update_norm={row['parameter_update_norm']:.3e} "
                    f"solver_iter={row['solver_iterations']} "
                    f"residual={row['solver_residual_norm']:.3e} "
                    f"seconds={row['step_seconds']:.3f}",
                    flush=True,
                )
    training_wall_seconds = time.perf_counter() - training_started
    checkpoint_dir = args.output / "checkpoint"
    checkpoint_dir.mkdir()
    checkpoint = tf.train.Checkpoint(model=model).write(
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
        "training_seconds": float(np.sum(seconds)),
        "training_wall_seconds": float(training_wall_seconds),
        "setup_seconds": float(training_started - wall_started),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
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
