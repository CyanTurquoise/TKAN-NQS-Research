"""Run the complementary hidden-carry arm on one GPU."""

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

from complementary_hidden_carry_model import build_model
from protocol import (
    DIAGNOSTIC_SAMPLES,
    DIAGNOSTIC_SEED,
    EXPECTED_PARAMETER_COUNT,
    EXPECTED_SOURCE_HASHES,
    FAILED_SHORTCUT_LAST_10_ENERGY_PER_SITE,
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
    "complementary_carry_full_batch_physics",
    FULL_BATCH_SOURCE / "physics.py",
)
train_module = load_module(
    "complementary_carry_full_batch_train",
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
        "Moss/Square/RNN.py": "locked Moss complementary-carry source evidence",
        "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/forget_bias_model.py": "immutable half-bias parent model",
        "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/training.csv": "locked half-bias parent trajectory",
        "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json": "locked half-bias parent result",
        "TKAN/TKAN_NQS/Option05_OutputGatedHiddenShortcut_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_output_gated_hidden_shortcut_l10_h128_s100_t500_seed101_no_chunk_20260826/training.csv": "locked failed o-gated shortcut trajectory",
        "TKAN/TKAN_NQS/Option05_OutputGatedHiddenShortcut_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_output_gated_hidden_shortcut_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json": "locked failed o-gated shortcut result",
    }
)

EXPERIMENT_SOURCE_ROLES = {
    "complementary_hidden_carry_model.py": "executed complementary-carry model",
    "protocol.py": "executed locked protocol",
    "run_experiment.py": "executed full-batch runner",
    "LITERATURE_RATIONALE.md": "primary-literature and local-evidence boundary",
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
    rho_initial = float(
        model.cell.complementary_hidden_carry_scale.numpy()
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
        "RUN_START model=option05_complementary_hidden_carry "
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
            loss, mean_energy, std_energy, imaginary_energy, mean_logp = train_step()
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
    tf.random.set_seed(DIAGNOSTIC_SEED)
    diagnostic_samples = model.sample(DIAGNOSTIC_SAMPLES)
    main_rms, carry_rms, carry_ratio, output_gate_mean = (
        model.hidden_carry_statistics(diagnostic_samples)
    )
    energies = np.asarray([row["energy_per_site"] for row in rows], np.float64)
    log_probabilities = np.asarray(
        [row["mean_log_probability"] for row in rows], np.float64
    )
    step_seconds = np.asarray([row["step_seconds"] for row in rows], np.float64)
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
        "last_10_mean_sampled_entropy_proxy_nats": float(-np.mean(log_probabilities[-10:])),
        "training_seconds": float(np.sum(step_seconds)),
        "training_wall_seconds": float(training_wall_seconds),
        "first_step_seconds": float(step_seconds[0]),
        "post_trace_median_step_seconds": float(np.median(step_seconds[1:])),
        "wall_seconds": float(time.perf_counter() - wall_started),
        "finished_at": datetime.now().astimezone().isoformat(),
        "checkpoint": checkpoint,
        "initial_complementary_hidden_carry_scale": rho_initial,
        "final_complementary_hidden_carry_scale": float(
            model.cell.complementary_hidden_carry_scale.numpy()
        ),
        "diagnostic_main_hidden_rms": float(main_rms.numpy()),
        "diagnostic_complementary_carry_rms": float(carry_rms.numpy()),
        "diagnostic_carry_to_main_rms_ratio": float(carry_ratio.numpy()),
        "diagnostic_output_gate_mean": float(output_gate_mean.numpy()),
        "diagnostic_sample_shape": list(diagnostic_samples.shape),
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
    }
    result["beat_half_forget_bias_parent"] = (
        result["last_10_mean_energy_per_site"] < PARENT_LAST_10_ENERGY_PER_SITE
    )
    result["beat_failed_o_gated_shortcut"] = (
        result["last_10_mean_energy_per_site"]
        < FAILED_SHORTCUT_LAST_10_ENERGY_PER_SITE
    )
    result["beat_previous_winner"] = result["beat_half_forget_bias_parent"]
    result["stage1_gate_beat_moss"] = (
        result["last_10_mean_energy_per_site"] < MOSS_LAST_10_ENERGY_PER_SITE
    )
    with (args.output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)
    print(
        f"RUN_DONE final={result['final_energy_per_site']:.8f} "
        f"last10={result['last_10_mean_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} "
        f"beat_parent={result['beat_half_forget_bias_parent']} "
        f"beat_moss={result['stage1_gate_beat_moss']} "
        f"rho={result['final_complementary_hidden_carry_scale']:.6f} "
        f"carry_main_ratio={result['diagnostic_carry_to_main_rms_ratio']:.6f} "
        f"training_seconds={result['training_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
