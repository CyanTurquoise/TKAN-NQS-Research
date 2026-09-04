"""Run one Moss-carry TKAN sequence arm on one required CUDA GPU."""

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
REPOSITORY = PROJECT.parents[3]
sys.path.insert(0, str(REPOSITORY))

from TKAN.MossCarryTKANSequence import (  # noqa: E402
    PeriodicMossCarryTKANNQS,
    assign_moss_initialization,
    initialization_record,
)
from physics import BarePeriodicHeisenbergHamiltonian  # noqa: E402
from protocol import (  # noqa: E402
    ARMS,
    EXPECTED_NONTRAINABLE_PARAMETER_COUNT,
    EXPECTED_PARAMETER_COUNT,
    LATTICE_SIZE,
    LEARNING_RATE,
    PRINT_EVERY,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    experiment_protocol,
)
from train import make_train_step  # noqa: E402


FIELDNAMES = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "gradient_global_norm",
    "memory_gain",
    "output_kan_gain",
    "effective_memory_gain",
    "effective_output_kan_gain",
    "learning_rate",
    "step_seconds",
    "cumulative_training_seconds",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_dependencies():
    package = PROJECT.parents[1]
    paths = {
        "MossCarryTKANSequence/model.py": package / "model.py",
        "MossCarryTKANSequence/nqs.py": package / "nqs.py",
        "MossCarryTKANSequence/initialization.py": package / "initialization.py",
        "experiment/physics.py": PROJECT / "physics.py",
        "experiment/train.py": PROJECT / "train.py",
        "experiment/protocol.py": PROJECT / "protocol.py",
        "experiment/run_experiment.py": PROJECT / "run_experiment.py",
        "experiment/evaluate_checkpoint.py": PROJECT / "evaluate_checkpoint.py",
        "experiment/run_all.py": PROJECT / "run_all.py",
        "experiment/analyze_results.py": PROJECT / "analyze_results.py",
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
        "visible_logical_gpus": [
            device.name for device in tf.config.list_logical_devices("GPU")
        ],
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
    parser.add_argument("--print-every", type=int, default=PRINT_EVERY)
    return parser.parse_args()


def main():
    args = parse_args()
    initialization_metadata = json.loads(args.initialization_manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    wall_started = time.perf_counter()
    started_at = datetime.now().astimezone()
    gpu_metadata = configure_gpu()
    random.seed(SEED)
    np.random.seed(SEED)
    keras.utils.set_random_seed(SEED)

    model = PeriodicMossCarryTKANNQS(
        LATTICE_SIZE,
        arm=args.arm,
        use_complex=True,
        h_symmetries=False,
        seed=SEED,
    )
    assign_moss_initialization(model, args.initialization)
    init_record = initialization_record(model)
    (args.output / "initialization.json").write_text(
        json.dumps(init_record, indent=2) + "\n"
    )
    if model.parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_PARAMETER_COUNT} trainables, found {model.parameter_count}"
        )
    if model.nontrainable_parameter_count != EXPECTED_NONTRAINABLE_PARAMETER_COUNT:
        raise RuntimeError(
            "unexpected nontrainable parameter count "
            f"{model.nontrainable_parameter_count}"
        )

    preflight_samples = model.sample(2)
    preflight_logp, preflight_logpsi = model.log_probsamps(
        preflight_samples, symmetrize=False, parity=False
    )
    setup_seconds = time.perf_counter() - wall_started
    hamiltonian = BarePeriodicHeisenbergHamiltonian(LATTICE_SIZE)
    optimizer = keras.optimizers.Adam(LEARNING_RATE)
    train_step = make_train_step(model, hamiltonian, optimizer, TRAIN_SAMPLES)
    protocol = experiment_protocol(
        args.arm,
        source_dependencies(),
        {
            "snapshot": str(args.initialization),
            "snapshot_sha256": file_sha256(args.initialization),
            "manifest": str(args.initialization_manifest),
            "manifest_sha256": file_sha256(args.initialization_manifest),
            "source_model_sha256": initialization_metadata["source_model_sha256"],
            "snapshot_semantics": initialization_metadata["snapshot_semantics"],
            "checkpoint_loaded": initialization_metadata["checkpoint_loaded"],
            "optimizer_updates_before_snapshot": initialization_metadata[
                "optimizer_updates_before_snapshot"
            ],
        },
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
        f"RUN_START arm={args.arm} L={LATTICE_SIZE} H=64 K=5 A=4 D=8 G=8 "
        f"steps={STEPS} samples={TRAIN_SAMPLES} lr={LEARNING_RATE} seed={SEED} "
        f"parameters={model.parameter_count} memory_mask={float(model.cell.memory_mask.numpy())} "
        f"output_mask={float(model.cell.output_kan_mask.numpy())} "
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
            memory_gain = float(model.cell.memory_gain.numpy())
            output_kan_gain = float(model.cell.output_kan_gain.numpy())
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
                "energy_per_site": float(mean_energy.numpy()) / protocol["num_spins"],
                "energy_std_per_site": float(std_energy.numpy()) / protocol["num_spins"],
                "energy_imaginary_per_site": float(imaginary_energy.numpy()) / protocol["num_spins"],
                "loss": float(loss.numpy()),
                "mean_log_probability": float(mean_log_probability.numpy()),
                "gradient_global_norm": float(gradient_global_norm.numpy()),
                "memory_gain": memory_gain,
                "output_kan_gain": output_kan_gain,
                "effective_memory_gain": float(model.cell.memory_mask.numpy()) * memory_gain,
                "effective_output_kan_gain": float(model.cell.output_kan_mask.numpy()) * output_kan_gain,
                "learning_rate": float(optimizer.learning_rate.numpy()),
                "step_seconds": step_seconds,
                "cumulative_training_seconds": time.perf_counter() - training_started,
            }
            rows.append(row)
            writer.writerow(row)
            handle.flush()
            if step == 1 or step % args.print_every == 0:
                print(
                    f"arm={args.arm} step={step} E/site={row['energy_per_site']:.8f} "
                    f"loss={row['loss']:.6f} grad={row['gradient_global_norm']:.6f} "
                    f"lambda={row['effective_memory_gain']:.6f} "
                    f"gamma={row['effective_output_kan_gain']:.6f} "
                    f"seconds={row['step_seconds']:.3f}",
                    flush=True,
                )
    training_wall_seconds = time.perf_counter() - training_started
    checkpoint_started = time.perf_counter()
    checkpoint_dir = args.output / "checkpoint"
    checkpoint_dir.mkdir()
    checkpoint = tf.train.Checkpoint(model=model).write(str(checkpoint_dir / "model"))
    checkpoint_seconds = time.perf_counter() - checkpoint_started

    energies = np.asarray([row["energy_per_site"] for row in rows], np.float64)
    seconds = np.asarray([row["step_seconds"] for row in rows], np.float64)
    result = {
        **protocol,
        "training_rows": len(rows),
        "preflight_sample_shape": list(preflight_samples.shape),
        "preflight_log_probability_shape": list(preflight_logp.shape),
        "preflight_log_amplitude_shape": list(preflight_logpsi.shape),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "training_seconds": float(np.sum(seconds)),
        "training_wall_seconds": training_wall_seconds,
        "setup_seconds": setup_seconds,
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "checkpoint_seconds": checkpoint_seconds,
        "final_memory_gain": float(model.cell.memory_gain.numpy()),
        "final_output_kan_gain": float(model.cell.output_kan_gain.numpy()),
        "final_effective_memory_gain": float(model.cell.memory_mask.numpy())
        * float(model.cell.memory_gain.numpy()),
        "final_effective_output_kan_gain": float(model.cell.output_kan_mask.numpy())
        * float(model.cell.output_kan_gain.numpy()),
        "checkpoint": checkpoint,
        "wall_seconds": time.perf_counter() - wall_started,
        "finished_at": datetime.now().astimezone().isoformat(),
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"RUN_DONE arm={args.arm} last10={result['last_10_mean_energy_per_site']:.8f} "
        f"lambda={result['final_effective_memory_gain']:.6f} "
        f"gamma={result['final_effective_output_kan_gain']:.6f} "
        f"training_seconds={result['training_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
