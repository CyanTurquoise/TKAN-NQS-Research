"""Run one exact-MOD TKAN arm on one explicitly visible GPU."""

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
    ARM_CONFIGS,
    BASELINE_ARTIFACTS,
    LATTICE_SIZE,
    LEARNING_RATE,
    PRINT_EVERY,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    experiment_protocol,
)
from tkan_modulus_models import build_model


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
FULL_BATCH_SOURCE = (
    WORKSPACE
    / "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822"
)
OPTION_SOURCE = (
    WORKSPACE
    / "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
)
BEST_SOURCE = (
    WORKSPACE
    / "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)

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


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


physics_module = load_module(
    "exact_mod_full_batch_physics",
    FULL_BATCH_SOURCE / "physics.py",
)
train_module = load_module(
    "exact_mod_full_batch_train",
    FULL_BATCH_SOURCE / "train.py",
)
HeisenbergHamiltonian = physics_module.HeisenbergHamiltonian
make_train_step = train_module.make_train_step


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_expected_sources(arm_id):
    if arm_id == "option5_mod":
        parent_protocol = load_module(
            "exact_mod_option_parent_protocol",
            WORKSPACE
            / "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/protocol.py",
        )
        expected = parent_protocol.EXPECTED_SOURCE_HASHES
    else:
        parent_protocol = load_module(
            "exact_mod_best_parent_protocol",
            BEST_SOURCE / "protocol.py",
        )
        expected = parent_protocol.EXPECTED_SOURCE_HASHES

    verified = {}
    for relative_path, expected_hash in expected.items():
        path = WORKSPACE / relative_path
        observed = sha256(path)
        if observed != expected_hash:
            raise RuntimeError(
                f"source hash mismatch for {relative_path}: "
                f"expected {expected_hash}, observed {observed}"
            )
        verified[relative_path] = {
            "sha256": observed,
            "role": "unchanged locked parent dependency",
            "verification": "matched_predeclared_sha256",
        }

    baseline_key = "option5" if arm_id == "option5_mod" else "best_bare"
    baseline = BASELINE_ARTIFACTS[baseline_key]
    for artifact_type in ("training", "result"):
        relative_path = baseline[artifact_type]
        observed = sha256(WORKSPACE / relative_path)
        expected_hash = baseline[f"{artifact_type}_sha256"]
        if observed != expected_hash:
            raise RuntimeError(
                f"baseline artifact hash mismatch for {relative_path}: "
                f"expected {expected_hash}, observed {observed}"
            )
        verified[str(relative_path)] = {
            "sha256": observed,
            "role": f"locked softmax parent {artifact_type} artifact",
            "verification": "matched_predeclared_sha256",
        }

    for filename, role in (
        ("tkan_modulus_models.py", "executed exact-MOD TKAN model"),
        ("protocol.py", "executed locked comparison protocol"),
        ("run_tkan_arm.py", "executed full-batch TKAN runner"),
        ("PAPER_SCOPE.md", "paper equation and transfer boundary"),
    ):
        path = PROJECT / filename
        verified[str(path.relative_to(WORKSPACE))] = {
            "sha256": sha256(path),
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


def finite_preflight(model):
    samples = model.sample(2)
    log_probabilities, log_amplitudes = model.log_probsamps(samples)
    if not np.all(np.isfinite(log_probabilities.numpy())):
        raise RuntimeError("non-finite preflight log probabilities")
    if not np.all(np.isfinite(log_amplitudes.numpy())):
        raise RuntimeError("non-finite preflight log amplitudes")
    return samples


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arm",
        required=True,
        choices=("option5_mod", "best_bare_mod"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--print-every", type=int, default=PRINT_EVERY)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True)
    started_at = datetime.now().astimezone()
    wall_started = time.perf_counter()
    visible_gpu, physical_gpus = configure_gpu()
    sources = verify_expected_sources(args.arm)
    config = ARM_CONFIGS[args.arm]

    random.seed(SEED)
    np.random.seed(SEED)
    keras.utils.set_random_seed(SEED)
    model = build_model(args.arm, LATTICE_SIZE, config["units"], SEED)
    preflight_samples = finite_preflight(model)
    if model.parameter_count != config["parameter_count"]:
        raise RuntimeError(
            f"expected {config['parameter_count']} parameters, "
            f"observed {model.parameter_count}"
        )

    hamiltonian = HeisenbergHamiltonian(LATTICE_SIZE)
    optimizer = keras.optimizers.Adam(LEARNING_RATE)
    train_step = make_train_step(
        model,
        hamiltonian,
        optimizer,
        samples_per_step=TRAIN_SAMPLES,
    )
    protocol = experiment_protocol(args.arm, sources)
    protocol.update(
        {
            "started_at": started_at.isoformat(),
            "python_version": sys.version.split()[0],
            "tensorflow_version": tf.__version__,
            "keras_version": keras.__version__,
            "cuda_visible_devices": visible_gpu,
            "visible_gpus": [device.name for device in physical_gpus],
            "print_every": args.print_every,
        }
    )
    with (args.output / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)

    print(
        f"RUN_START arm={args.arm} L={LATTICE_SIZE} H={config['units']} "
        f"steps={STEPS} samples={TRAIN_SAMPLES} lr={LEARNING_RATE} "
        f"seed={SEED} parameters={model.parameter_count} exact_mod=True "
        f"gpus={physical_gpus}",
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
            outputs = train_step()
            if not all(
                np.all(np.isfinite(output.numpy())) for output in outputs
            ):
                raise RuntimeError(f"non-finite training output at step {step}")
            loss, mean_energy, std_energy, imaginary_energy, mean_logp = outputs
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
            rows.append(row)
            writer.writerow(row)
            handle.flush()
            if args.print_every and (step == 1 or step % args.print_every == 0):
                print(
                    f"arm={args.arm} step={step} "
                    f"E/site={row['energy_per_site']:.8f} "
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
    step_seconds = np.asarray(
        [row["step_seconds"] for row in rows], np.float64
    )
    positive_jumps = np.diff(energies)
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
        "last_50_energy_std_per_site": float(np.std(energies[-50:], ddof=1)),
        "largest_positive_energy_jump_per_site": float(np.max(positive_jumps)),
        "largest_positive_energy_jump_step": int(np.argmax(positive_jumps) + 2),
        "final_minus_first_energy_per_site": float(energies[-1] - energies[0]),
        "delta_last_10_vs_parent_per_site": float(
            np.mean(energies[-10:])
            - config["parent_last_10_energy_per_site"]
        ),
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
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
    }
    with (args.output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"RUN_DONE arm={args.arm} final={result['final_energy_per_site']:.8f} "
        f"last10={result['last_10_mean_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} "
        f"delta_vs_parent={result['delta_last_10_vs_parent_per_site']:.8f} "
        f"training_seconds={result['training_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
