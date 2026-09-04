"""Run the direction-scaled vertical-hidden Option-5 ablation."""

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
    EXPECTED_PARAMETER_COUNT, EXPECTED_SOURCE_HASHES, LATTICE_SIZE,
    LEARNING_RATE, PRINT_EVERY, SEED, STEPS, TRAIN_SAMPLES, UNITS,
    experiment_protocol,
)
from scaled_vertical_hidden_model import build_model


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
FULL_BATCH_SOURCE = WORKSPACE / "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


physics_module = load_module("scaled_vertical_physics", FULL_BATCH_SOURCE / "physics.py")
train_module = load_module("scaled_vertical_train", FULL_BATCH_SOURCE / "train.py")
HeisenbergHamiltonian = physics_module.HeisenbergHamiltonian
make_train_step = train_module.make_train_step
FIELDNAMES = (
    "step", "energy_per_site", "energy_std_per_site",
    "energy_imaginary_per_site", "loss", "mean_log_probability",
    "learning_rate", "step_seconds",
)


def verified_sources():
    verified = {}
    for relative_path, expected in EXPECTED_SOURCE_HASHES.items():
        path = WORKSPACE / relative_path
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != expected:
            raise RuntimeError(
                f"source hash mismatch for {relative_path}: expected {expected}, observed {observed}"
            )
        verified[relative_path] = observed
    return verified


def configure_gpu():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must name exactly one GPU")
    physical = tf.config.list_physical_devices("GPU")
    if len(physical) != 1:
        raise RuntimeError(f"expected exactly one visible GPU, observed {physical}")
    tf.config.experimental.set_memory_growth(physical[0], True)
    return visible, physical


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
    preflight_samples = model.sample(2)
    preflight_logp, preflight_logpsi = model.log_probsamps(preflight_samples)
    if not np.all(np.isfinite(preflight_logp.numpy())) or not np.all(np.isfinite(preflight_logpsi.numpy())):
        raise RuntimeError("non-finite model preflight")
    if model.parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(f"expected {EXPECTED_PARAMETER_COUNT} parameters, observed {model.parameter_count}")
    hamiltonian = HeisenbergHamiltonian(LATTICE_SIZE)
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
    train_step = make_train_step(model, hamiltonian, optimizer, samples_per_step=TRAIN_SAMPLES)
    protocol = experiment_protocol(sources)
    protocol.update({
        "started_at": started_at.isoformat(),
        "python_version": sys.version.split()[0],
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "cuda_visible_devices": visible_gpu,
        "visible_gpus": [device.name for device in physical_gpus],
        "print_every": args.print_every,
    })
    with (args.output / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)
    print(
        f"RUN_START model=option05_scaled_vertical_hidden L={LATTICE_SIZE} H={UNITS} "
        f"steps={STEPS} samples={TRAIN_SAMPLES} lr={LEARNING_RATE} seed={SEED} "
        f"parameters={model.parameter_count} marshall=False full_batch=True gpus={physical_gpus}",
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
            loss, mean_energy, std_energy, imaginary_energy, mean_log_probability = train_step()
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
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer).write(str(checkpoint_dir / "model"))
    energies = np.asarray([row["energy_per_site"] for row in rows], np.float64)
    logp = np.asarray([row["mean_log_probability"] for row in rows], np.float64)
    seconds = np.asarray([row["step_seconds"] for row in rows], np.float64)
    scale = np.asarray(model.vertical_hidden_scale.numpy(), np.float64)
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
        "final_sampled_entropy_proxy_nats": float(-logp[-1]),
        "last_10_mean_sampled_entropy_proxy_nats": float(-np.mean(logp[-10:])),
        "vertical_scale_mean": float(np.mean(scale)),
        "vertical_scale_std": float(np.std(scale)),
        "vertical_scale_min": float(np.min(scale)),
        "vertical_scale_max": float(np.max(scale)),
        "training_seconds": float(np.sum(seconds)),
        "training_wall_seconds": float(training_wall_seconds),
        "first_step_seconds": float(seconds[0]),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "wall_seconds": float(time.perf_counter() - wall_started),
        "finished_at": datetime.now().astimezone().isoformat(),
        "checkpoint": checkpoint,
        "trainable_variable_devices": sorted({
            (variable.value.device if hasattr(variable, "value") else variable.device)
            for variable in model.trainable_variables
        }),
    }
    gates = protocol["advance_gate"]
    result["beat_parent"] = result["last_10_mean_energy_per_site"] < gates["beat_parent"]
    result["beat_fixed_vertical"] = result["last_10_mean_energy_per_site"] < gates["beat_fixed_vertical"]
    result["stage1_gate_beat_moss"] = result["last_10_mean_energy_per_site"] < gates["complete_stage1_beat_moss"]
    with (args.output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)
    print(
        f"RUN_DONE final={result['final_energy_per_site']:.8f} last10={result['last_10_mean_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} beat_fixed={result['beat_fixed_vertical']} "
        f"beat_moss={result['stage1_gate_beat_moss']} scale_mean={result['vertical_scale_mean']:.4f} "
        f"training_seconds={result['training_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
