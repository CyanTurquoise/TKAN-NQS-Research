"""Run the phase-first schedule on the unchanged fixed-vertical model."""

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

from phase_warmup_train import make_selected_variable_train_step
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    EXPECTED_SOURCE_HASHES,
    LATTICE_SIZE,
    LEARNING_RATE,
    PHASE_ONLY_STEPS,
    PRINT_EVERY,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
VERTICAL_SOURCE = (
    PROJECT.parent
    / "Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825"
)
FULL_BATCH_SOURCE = (
    WORKSPACE
    / "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822"
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vertical_model = load_module(
    "phase_warmup_vertical_model", VERTICAL_SOURCE / "vertical_hidden_model.py"
)
full_batch_physics = load_module(
    "phase_warmup_full_batch_physics", FULL_BATCH_SOURCE / "physics.py"
)
full_batch_train = load_module(
    "phase_warmup_full_batch_train", FULL_BATCH_SOURCE / "train.py"
)
build_model = vertical_model.build_model
HeisenbergHamiltonian = full_batch_physics.HeisenbergHamiltonian
make_train_step = full_batch_train.make_train_step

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
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py": "unchanged parent snake NQS",
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/experimental_tkan.py": "unchanged TKAN cell and SineKAN branches",
    "TKAN/TKAN_NQS/Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825/vertical_hidden_model.py": "executed unchanged best bare model",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": "unchanged full-batch Heisenberg local energy",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": "unchanged joint VMC update",
    "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825/wide_sinekan/training.csv": "locked parent trajectory",
    "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825/wide_sinekan/result.json": "locked parent result",
    "TKAN/TKAN_NQS/Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_vertical_hidden_l10_h128_s100_t500_seed101_no_chunk_20260825/training.csv": "locked fixed-vertical trajectory",
    "TKAN/TKAN_NQS/Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_vertical_hidden_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json": "locked fixed-vertical result",
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/training.csv": "locked bare Moss trajectory",
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/result.json": "locked bare Moss result",
}

EXPERIMENT_SOURCE_ROLES = {
    "TKAN/TKAN_NQS/Option05_PhaseWarmup_L10_H128_S100_T500_Seed101_NoChunk_20260825/phase_warmup_train.py": "executed selected-variable VMC step",
    "TKAN/TKAN_NQS/Option05_PhaseWarmup_L10_H128_S100_T500_Seed101_NoChunk_20260825/protocol.py": "executed locked protocol",
    "TKAN/TKAN_NQS/Option05_PhaseWarmup_L10_H128_S100_T500_Seed101_NoChunk_20260825/run_experiment.py": "executed schedule runner",
    "TKAN/TKAN_NQS/Option05_PhaseWarmup_L10_H128_S100_T500_Seed101_NoChunk_20260825/LITERATURE_RATIONALE.md": "verified literature and transfer boundaries",
}


def verified_sources():
    sources = {}
    for relative_path, expected in EXPECTED_SOURCE_HASHES.items():
        observed = hashlib.sha256((WORKSPACE / relative_path).read_bytes()).hexdigest()
        if observed != expected:
            raise RuntimeError(
                f"source hash mismatch for {relative_path}: expected {expected}, observed {observed}"
            )
        sources[relative_path] = {
            "sha256": observed,
            "role": SOURCE_ROLES[relative_path],
            "verification": "matched_predeclared_sha256",
        }
    for relative_path, role in EXPERIMENT_SOURCE_ROLES.items():
        sources[relative_path] = {
            "sha256": hashlib.sha256((WORKSPACE / relative_path).read_bytes()).hexdigest(),
            "role": role,
            "verification": "recorded_at_launch",
        }
    return sources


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
    tf.keras.utils.set_random_seed(SEED)
    model = build_model(LATTICE_SIZE, UNITS, SEED)
    preflight_samples = finite_preflight(model)
    if model.parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_PARAMETER_COUNT} parameters, observed {model.parameter_count}"
        )

    hamiltonian = HeisenbergHamiltonian(LATTICE_SIZE)
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
    optimizer.build(model.trainable_variables)
    phase_variables = tuple(model.phase_head.trainable_variables)
    phase_train_step = make_selected_variable_train_step(
        model,
        hamiltonian,
        optimizer,
        phase_variables,
        samples_per_step=TRAIN_SAMPLES,
    )
    joint_train_step = make_train_step(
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
            "phase_only_variable_count": len(phase_variables),
            "phase_only_parameter_count": sum(
                int(np.prod(variable.shape)) for variable in phase_variables
            ),
        }
    )
    with (args.output / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)

    print(
        f"RUN_START model=option05_fixed_vertical_phase_warmup L={LATTICE_SIZE} "
        f"H={UNITS} steps={STEPS} phase_only_steps={PHASE_ONLY_STEPS} "
        f"samples={TRAIN_SAMPLES} lr={LEARNING_RATE} seed={SEED} "
        f"parameters={model.parameter_count} marshall=False full_batch=True "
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
            if step <= PHASE_ONLY_STEPS:
                values = phase_train_step()
                stage = "phase_only"
            else:
                values = joint_train_step()
                stage = "joint"
            loss, mean_energy, std_energy, imaginary_energy, mean_log_probability = values
            row = {
                "step": step,
                "energy_per_site": float(mean_energy.numpy()) / model.num_spins,
                "energy_std_per_site": float(std_energy.numpy()) / model.num_spins,
                "energy_imaginary_per_site": float(imaginary_energy.numpy()) / model.num_spins,
                "loss": float(loss.numpy()),
                "mean_log_probability": float(mean_log_probability.numpy()),
                "learning_rate": float(optimizer.learning_rate.numpy()),
                "step_seconds": time.perf_counter() - step_started,
            }
            rows.append(row)
            writer.writerow(row)
            handle.flush()
            if args.print_every and (
                step == 1
                or step == PHASE_ONLY_STEPS
                or step == PHASE_ONLY_STEPS + 1
                or step % args.print_every == 0
            ):
                print(
                    f"step={step} stage={stage} E/site={row['energy_per_site']:.8f} "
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
    result = {
        **protocol,
        "training_rows": len(rows),
        "optimizer_iterations": int(optimizer.iterations.numpy()),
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
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
    }
    result["beat_option05_parent"] = result["last_10_mean_energy_per_site"] < protocol["advance_gate"]["beat_option05_parent"]
    result["beat_fixed_vertical_hidden"] = result["last_10_mean_energy_per_site"] < protocol["advance_gate"]["beat_fixed_vertical_hidden"]
    result["stage1_gate_beat_moss"] = result["last_10_mean_energy_per_site"] < protocol["advance_gate"]["complete_stage1_beat_moss"]
    with (args.output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"RUN_DONE final={result['final_energy_per_site']:.8f} "
        f"last10={result['last_10_mean_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} "
        f"beat_parent={result['beat_option05_parent']} "
        f"beat_fixed={result['beat_fixed_vertical_hidden']} "
        f"beat_moss={result['stage1_gate_beat_moss']} "
        f"training_seconds={result['training_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
