"""Run the full-Z2 wide B-spline counterpart on one explicit GPU."""

import argparse
import csv
import hashlib
import importlib.util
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

from protocol import (
    EXPECTED_EFFECTIVE_PARAMETER_COUNT,
    EXPECTED_RAW_PARAMETER_COUNT,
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
from z2_bspline_model import build_model


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
FULL_BATCH_SOURCE = (
    WORKSPACE
    / "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822"
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


physics_module = load_module(
    "wide_bspline_full_z2_full_batch_physics", FULL_BATCH_SOURCE / "physics.py"
)
train_module = load_module(
    "wide_bspline_full_z2_full_batch_train", FULL_BATCH_SOURCE / "train.py"
)
HeisenbergHamiltonian = physics_module.HeisenbergHamiltonian
make_train_step = train_module.make_train_step


FIELDNAMES = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "learning_rate",
    "step_seconds",
)


SOURCE_ROLES = {
    "TKAN/Env/TKANQS/lib/python3.12/site-packages/keras_efficient_kan/kan.py": (
        "immutable installed KANLinear equations"
    ),
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/experimental_tkan.py": (
        "immutable parent wide TKAN cell and branch selection"
    ),
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py": (
        "immutable option-2 snake NQS and configuration"
    ),
    "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/protocol.py": (
        "immutable matched wide-B-spline parent protocol"
    ),
    "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825/wide_bspline/training.csv": (
        "locked wide-B-spline parent trajectory"
    ),
    "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825/wide_bspline/result.json": (
        "locked wide-B-spline parent result"
    ),
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": (
        "immutable full-batch periodic Heisenberg local energy"
    ),
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": (
        "immutable full-batch VMC update"
    ),
}

EXPERIMENT_SOURCE_ROLES = {
    "z2_bspline_model.py": "executed full-Z2 wide B-spline model",
    "protocol.py": "executed locked protocol",
    "run_experiment.py": "executed full-batch runner",
    "LITERATURE_RATIONALE.md": "symmetry and transfer boundary",
    "README.md": "experiment contract and verification guide",
}


def verified_sources():
    verified = {}
    for relative_path, expected in EXPECTED_SOURCE_HASHES.items():
        path = WORKSPACE / relative_path
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != expected:
            raise RuntimeError(
                f"source hash mismatch for {relative_path}: "
                f"expected {expected}, observed {observed}"
            )
        verified[relative_path] = {
            "sha256": observed,
            "role": SOURCE_ROLES[relative_path],
            "verification": "matched_predeclared_sha256",
        }
    for filename, role in EXPERIMENT_SOURCE_ROLES.items():
        path = PROJECT / filename
        relative_path = str(path.relative_to(WORKSPACE))
        verified[relative_path] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "role": role,
            "verification": "recorded_at_launch",
        }
    return verified


def configure_gpu():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or "," in visible:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must name exactly one GPU")
    physical = tf.config.list_physical_devices("GPU")
    if len(physical) != 1:
        raise RuntimeError(f"expected exactly one visible GPU, observed {physical}")
    tf.config.experimental.set_memory_growth(physical[0], True)
    return visible, physical


def fixed_flip_probe(num_spins):
    indices = tf.range(num_spins, dtype=tf.int32)
    alternating = tf.cast(tf.math.floormod(indices, 2), tf.float32)
    period_four = tf.cast(tf.math.floormod(indices // 2, 2), tf.float32)
    return tf.stack(
        (
            tf.zeros((num_spins,), tf.float32),
            tf.ones((num_spins,), tf.float32),
            alternating,
            period_four,
        ),
        axis=0,
    )


def symmetry_errors(model, samples):
    probability, log_psi = model.log_probsamps(samples)
    flipped_probability, flipped_log_psi = model.log_probsamps(1.0 - samples)
    return {
        "max_global_flip_log_probability_error": float(
            tf.reduce_max(tf.abs(probability - flipped_probability)).numpy()
        ),
        "max_global_flip_complex_log_psi_error": float(
            tf.reduce_max(tf.abs(log_psi - flipped_log_psi)).numpy()
        ),
    }


def finite_preflight(model):
    samples = model.sample(2)
    log_probability, log_psi = model.log_probsamps(samples)
    if not np.all(np.isfinite(log_probability.numpy())):
        raise RuntimeError("non-finite preflight log probabilities")
    if not np.all(np.isfinite(log_psi.numpy())):
        raise RuntimeError("non-finite preflight log amplitudes")
    errors = symmetry_errors(model, fixed_flip_probe(model.num_spins))
    if errors["max_global_flip_complex_log_psi_error"] > 3e-5:
        raise RuntimeError(f"global-spin-flip preflight failed: {errors}")
    return samples, errors


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--print-every", type=int, default=PRINT_EVERY)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True)
    started_at = datetime.now().astimezone()
    wall_started = time.perf_counter()
    visible_gpu, physical_gpus = configure_gpu()
    sources = verified_sources()

    random.seed(SEED)
    np.random.seed(SEED)
    keras.utils.set_random_seed(SEED)
    model = build_model(LATTICE_SIZE, UNITS, SEED)
    preflight_samples, preflight_symmetry = finite_preflight(model)
    if model.raw_parameter_count != EXPECTED_RAW_PARAMETER_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_RAW_PARAMETER_COUNT} raw parameters, "
            f"observed {model.raw_parameter_count}"
        )
    if model.effective_parameter_count != EXPECTED_EFFECTIVE_PARAMETER_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_EFFECTIVE_PARAMETER_COUNT} effective parameters, "
            f"observed {model.effective_parameter_count}"
        )

    hamiltonian = HeisenbergHamiltonian(LATTICE_SIZE)
    optimizer = keras.optimizers.Adam(LEARNING_RATE)
    train_step = make_train_step(
        model,
        hamiltonian,
        optimizer,
        samples_per_step=TRAIN_SAMPLES,
    )
    protocol = experiment_protocol(sources)
    protocol.update(
        {
            "started_at": started_at.isoformat(),
            "python_version": sys.version.split()[0],
            "tensorflow_version": tf.__version__,
            "keras_version": keras.__version__,
            "cuda_visible_devices": visible_gpu,
            "visible_gpus": [device.name for device in physical_gpus],
            "print_every": args.print_every,
            "preflight_symmetry_errors": preflight_symmetry,
        }
    )
    with (args.output / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)

    print(
        f"RUN_START model=wide_bspline_full_z2 L={LATTICE_SIZE} "
        f"H={UNITS} steps={STEPS} samples={TRAIN_SAMPLES} "
        f"lr={LEARNING_RATE} seed={SEED} "
        f"raw_parameters={model.raw_parameter_count} "
        f"effective_parameters={model.effective_parameter_count} "
        f"internal_global_spin_flip_z2=True marshall=False "
        f"full_batch=True gpus={physical_gpus}",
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
            loss, mean_energy, std_energy, imaginary_energy, mean_logp = train_step()
            row = {
                "step": step,
                "energy_per_site": float(mean_energy.numpy()) / model.num_spins,
                "energy_std_per_site": float(std_energy.numpy()) / model.num_spins,
                "energy_imaginary_per_site": (
                    float(imaginary_energy.numpy()) / model.num_spins
                ),
                "loss": float(loss.numpy()),
                "mean_log_probability": float(mean_logp.numpy()),
                "learning_rate": float(optimizer.learning_rate.numpy()),
                "step_seconds": time.perf_counter() - step_started,
            }
            if not all(np.isfinite(value) for key, value in row.items() if key != "step"):
                raise FloatingPointError(f"non-finite training row at step {step}: {row}")
            rows.append(row)
            writer.writerow(row)
            handle.flush()
            if args.print_every and (step == 1 or step % args.print_every == 0):
                print(
                    f"step={step} E/site={row['energy_per_site']:.8f} "
                    f"Im(E)/site={row['energy_imaginary_per_site']:.3e} "
                    f"loss={row['loss']:.6f} seconds={row['step_seconds']:.3f}",
                    flush=True,
                )
    training_wall_seconds = time.perf_counter() - training_started

    checkpoint_dir = args.output / "checkpoint"
    checkpoint_dir.mkdir()
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer).write(
        str(checkpoint_dir / "model")
    )
    energies = np.asarray([row["energy_per_site"] for row in rows], np.float64)
    log_probabilities = np.asarray(
        [row["mean_log_probability"] for row in rows], np.float64
    )
    step_seconds = np.asarray([row["step_seconds"] for row in rows], np.float64)
    final_symmetry = symmetry_errors(model, fixed_flip_probe(model.num_spins))
    result = {
        **protocol,
        "training_rows": len(rows),
        "preflight_sample_shape": list(preflight_samples.shape),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "final_minus_first_energy_per_site": float(energies[-1] - energies[0]),
        "final_sampled_entropy_proxy_nats": float(-log_probabilities[-1]),
        "last_10_mean_sampled_entropy_proxy_nats": float(
            -np.mean(log_probabilities[-10:])
        ),
        "training_seconds": float(np.sum(step_seconds)),
        "training_wall_seconds": float(training_wall_seconds),
        "first_step_seconds": float(step_seconds[0]),
        "post_trace_median_step_seconds": float(np.median(step_seconds[1:])),
        "wall_seconds": float(time.perf_counter() - wall_started),
        "finished_at": datetime.now().astimezone().isoformat(),
        "checkpoint": checkpoint,
        **final_symmetry,
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
    }
    with (args.output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"RUN_DONE final={result['final_energy_per_site']:.8f} "
        f"last10={result['last_10_mean_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} "
        f"flip_logpsi_error={result['max_global_flip_complex_log_psi_error']:.3e} "
        f"training_seconds={result['training_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
