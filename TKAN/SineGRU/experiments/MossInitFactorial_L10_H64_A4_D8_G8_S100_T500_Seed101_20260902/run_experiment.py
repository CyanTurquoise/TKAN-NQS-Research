"""Run one arm of the SineGRU Moss-compatible initialization factorial."""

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
SOURCE = PROJECT / "source"
sys.path.insert(0, str(SOURCE))

from SineGRU import PeriodicSineGRUNQS
from initialization import (
    assign_moss_initialization,
    initialization_record,
    sha256,
)
from physics import BarePeriodicHeisenbergHamiltonian
from protocol import (
    ARMS,
    ARM_CONFIGS,
    EXPECTED_PARAMETER_COUNT,
    LATTICE_SIZE,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    experiment_protocol,
)
from train import make_train_step


FIELDNAMES = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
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
        "source/SineGRU/model.py": SOURCE / "SineGRU" / "model.py",
        "source/SineGRU/nqs.py": SOURCE / "SineGRU" / "nqs.py",
        "source/SineGRU/__init__.py": SOURCE / "SineGRU" / "__init__.py",
        "initialization.py": PROJECT / "initialization.py",
        "physics.py": PROJECT / "physics.py",
        "train.py": PROJECT / "train.py",
        "protocol.py": PROJECT / "protocol.py",
        "run_experiment.py": PROJECT / "run_experiment.py",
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
        "gpu_details": details,
        "gpu_probe_device": probe.device,
        "gpu_probe_sum": float(tf.reduce_sum(probe).numpy()),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--initialization-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--print-every", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    arm_config = ARM_CONFIGS[args.arm]
    initialization_metadata = json.loads(args.initialization_manifest.read_text())
    if initialization_metadata["seed"] != SEED:
        raise RuntimeError("Moss initialization seed does not match protocol")
    if initialization_metadata["hidden_units"] != 64:
        raise RuntimeError("Moss initialization hidden width does not match")
    if initialization_metadata["snapshot_sha256"] != sha256(args.initialization):
        raise RuntimeError("Moss initialization snapshot hash mismatch")
    if initialization_metadata["checkpoint_loaded"]:
        raise RuntimeError("Moss snapshot must be untrained initialization")
    if initialization_metadata["optimizer_updates_before_snapshot"] != 0:
        raise RuntimeError("Moss snapshot contains optimized weights")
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
    assign_moss_initialization(
        model,
        args.initialization,
        arm_config["recurrent_initialization"],
        arm_config["head_initialization"],
    )
    init_record = initialization_record(model)
    (args.output / "initialization.json").write_text(
        json.dumps(init_record, indent=2) + "\n"
    )
    if model.parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_PARAMETER_COUNT} parameters, "
            f"found {model.parameter_count}"
        )

    preflight_samples = model.sample(2)
    preflight_log_probabilities, preflight_log_amplitudes = model.log_probsamps(
        preflight_samples,
        symmetrize=False,
        parity=False,
    )
    hamiltonian = BarePeriodicHeisenbergHamiltonian(LATTICE_SIZE)
    optimizer = keras.optimizers.Adam(LEARNING_RATE)
    train_step = make_train_step(model, hamiltonian, optimizer, TRAIN_SAMPLES)

    protocol = experiment_protocol(
        source_dependencies(),
        args.arm,
        initialization_metadata,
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
        f"RUN_START arm={args.arm} "
        f"recurrent={arm_config['recurrent_initialization']} "
        f"heads={arm_config['head_initialization']} "
        f"parameters={model.parameter_count} "
        f"candidate_update_correlation="
        f"{init_record['candidate_update_hidden_correlation']:.6f} "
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
                mean_energy,
                std_energy,
                imaginary_energy,
                mean_log_probability,
                gradient_global_norm,
            ) = train_step()
            step_seconds = time.perf_counter() - step_started
            row = {
                "step": step,
                "energy_per_site": float(mean_energy.numpy())
                / protocol["num_spins"],
                "energy_std_per_site": float(std_energy.numpy())
                / protocol["num_spins"],
                "energy_imaginary_per_site": float(imaginary_energy.numpy())
                / protocol["num_spins"],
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
                    f"arm={args.arm} step={step} "
                    f"E/site={row['energy_per_site']:.8f} "
                    f"loss={row['loss']:.6f} "
                    f"grad_norm={row['gradient_global_norm']:.6f} "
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
    final_record = initialization_record(model)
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
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "last_50_sd_across_correlated_steps": float(
            np.std(energies[-50:], ddof=0)
        ),
        "recorded_step_seconds": float(np.sum(seconds)),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "initial_candidate_update_hidden_correlation": init_record[
            "candidate_update_hidden_correlation"
        ],
        "final_candidate_update_hidden_correlation": final_record[
            "candidate_update_hidden_correlation"
        ],
        "checkpoint": checkpoint,
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
        "wall_seconds": float(time.perf_counter() - wall_started),
        "finished_at": datetime.now().astimezone().isoformat(),
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"RUN_DONE arm={args.arm} "
        f"first={result['first_energy_per_site']:.8f} "
        f"final={result['final_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f}@"
        f"{result['best_energy_step']} "
        f"last10={result['last_10_mean_energy_per_site']:.8f} "
        f"seconds={result['recorded_step_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
