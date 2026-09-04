"""Run scalar plus centered-vector KAN cell-write strength on one GPU."""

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
    EXPECTED_PARAMETER_COUNT,
    EXPECTED_SOURCE_HASHES,
    FAILED_VECTOR_LAST_10_ENERGY_PER_SITE,
    LATTICE_SIZE,
    LEARNING_RATE,
    MOSS_LAST_10_ENERGY_PER_SITE,
    PARENT_LAST_10_ENERGY_PER_SITE,
    PRINT_EVERY,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from scalar_centered_cell_write_model import build_model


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
    "scalar_centered_cell_write_full_batch_physics",
    FULL_BATCH_SOURCE / "physics.py",
)
train_module = load_module(
    "scalar_centered_cell_write_full_batch_train",
    FULL_BATCH_SOURCE / "train.py",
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
    path: "locked parent source or completed evidence artifact"
    for path in EXPECTED_SOURCE_HASHES
}
SOURCE_ROLES.update(
    {
        "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/forget_bias_model.py": "immutable half-bias scalar parent model",
        "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/training.csv": "locked half-bias scalar parent trajectory",
        "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json": "locked half-bias scalar parent result",
        "TKAN/TKAN_NQS/Option05_VectorKANCellWriteScale_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_vector_kan_cell_write_scale_l10_h128_s100_t500_seed101_no_chunk_20260826/training.csv": "locked failed free-vector beta trajectory",
        "TKAN/TKAN_NQS/Option05_VectorKANCellWriteScale_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_vector_kan_cell_write_scale_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json": "locked failed free-vector beta result",
    }
)

EXPERIMENT_SOURCE_ROLES = {
    "scalar_centered_cell_write_model.py": "executed scalar-centered-vector model",
    "protocol.py": "executed locked protocol",
    "run_experiment.py": "executed full-batch runner",
    "LITERATURE_RATIONALE.md": "verified literature and checkpoint boundary",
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


def finite_preflight(model):
    samples = model.sample(2)
    logp, logpsi = model.log_probsamps(samples)
    if not np.all(np.isfinite(logp.numpy())):
        raise RuntimeError("non-finite preflight log probabilities")
    if not np.all(np.isfinite(logpsi.numpy())):
        raise RuntimeError("non-finite preflight log amplitudes")
    return samples


def vector_statistics(values):
    values = np.asarray(values)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "l2": float(np.linalg.norm(values)),
    }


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
    preflight_samples = finite_preflight(model)
    if model.parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_PARAMETER_COUNT} parameters, "
            f"observed {model.parameter_count}"
        )
    scalar_initial = float(model.cell.kan_cell_write_scale.numpy())
    raw_deviation_initial = (
        model.cell.kan_cell_write_deviation.numpy().copy()
    )
    effective_beta_initial = (
        model.cell.effective_kan_cell_write_scale().numpy().copy()
    )

    hamiltonian = HeisenbergHamiltonian(LATTICE_SIZE)
    optimizer = keras.optimizers.Adam(LEARNING_RATE)
    train_step = make_train_step(
        model, hamiltonian, optimizer, samples_per_step=TRAIN_SAMPLES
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
        }
    )
    with (args.output / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)

    print(
        "RUN_START model=option05_scalar_centered_vector_kan_cell_write "
        f"L={LATTICE_SIZE} H={UNITS} steps={STEPS} "
        f"samples={TRAIN_SAMPLES} lr={LEARNING_RATE} seed={SEED} "
        f"parameters={model.parameter_count} marshall=False "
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
            loss, mean_energy, std_energy, imaginary_energy, mean_logp = (
                train_step()
            )
            row = {
                "step": step,
                "energy_per_site": float(mean_energy.numpy()) / model.num_spins,
                "energy_std_per_site": float(std_energy.numpy()) / model.num_spins,
                "energy_imaginary_per_site": float(imaginary_energy.numpy()) / model.num_spins,
                "loss": float(loss.numpy()),
                "mean_log_probability": float(mean_logp.numpy()),
                "learning_rate": float(optimizer.learning_rate.numpy()),
                "step_seconds": time.perf_counter() - step_started,
            }
            rows.append(row)
            writer.writerow(row)
            handle.flush()
            if args.print_every and (
                step == 1 or step % args.print_every == 0
            ):
                print(
                    f"step={step} E/site={row['energy_per_site']:.8f} "
                    f"Im(E)/site={row['energy_imaginary_per_site']:.3e} "
                    f"loss={row['loss']:.6f} "
                    f"seconds={row['step_seconds']:.3f}",
                    flush=True,
                )
    training_wall_seconds = time.perf_counter() - training_started

    checkpoint_dir = args.output / "checkpoint"
    checkpoint_dir.mkdir()
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer).write(
        str(checkpoint_dir / "model")
    )
    energies = np.asarray(
        [row["energy_per_site"] for row in rows], np.float64
    )
    log_probabilities = np.asarray(
        [row["mean_log_probability"] for row in rows], np.float64
    )
    step_seconds = np.asarray(
        [row["step_seconds"] for row in rows], np.float64
    )
    scalar_final = float(model.cell.kan_cell_write_scale.numpy())
    raw_deviation_final = model.cell.kan_cell_write_deviation.numpy()
    centered_deviation_final = (
        raw_deviation_final - np.mean(raw_deviation_final)
    )
    effective_beta_final = (
        model.cell.effective_kan_cell_write_scale().numpy()
    )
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
        "initial_scalar_beta": scalar_initial,
        "final_scalar_beta": scalar_final,
        "initial_raw_deviation_statistics": vector_statistics(
            raw_deviation_initial
        ),
        "final_raw_deviation_statistics": vector_statistics(
            raw_deviation_final
        ),
        "final_centered_deviation_statistics": vector_statistics(
            centered_deviation_final
        ),
        "initial_effective_beta_statistics": vector_statistics(
            effective_beta_initial
        ),
        "final_effective_beta_statistics": vector_statistics(
            effective_beta_final
        ),
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
    }
    result["beat_half_forget_bias_parent"] = (
        result["last_10_mean_energy_per_site"]
        < PARENT_LAST_10_ENERGY_PER_SITE
    )
    result["beat_previous_winner"] = result[
        "beat_half_forget_bias_parent"
    ]
    result["beat_failed_free_vector"] = (
        result["last_10_mean_energy_per_site"]
        < FAILED_VECTOR_LAST_10_ENERGY_PER_SITE
    )
    result["stage1_gate_beat_moss"] = (
        result["last_10_mean_energy_per_site"]
        < MOSS_LAST_10_ENERGY_PER_SITE
    )
    with (args.output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"RUN_DONE final={result['final_energy_per_site']:.8f} "
        f"last10={result['last_10_mean_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} "
        f"beat_parent={result['beat_half_forget_bias_parent']} "
        f"beat_vector={result['beat_failed_free_vector']} "
        f"beat_moss={result['stage1_gate_beat_moss']} "
        f"scalar_beta={result['final_scalar_beta']:.6f} "
        "centered_deviation_l2="
        f"{result['final_centered_deviation_statistics']['l2']:.6f} "
        f"training_seconds={result['training_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
