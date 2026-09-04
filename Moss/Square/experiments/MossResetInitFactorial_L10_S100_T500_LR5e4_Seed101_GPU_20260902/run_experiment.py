"""Run one reset-by-initialization factorial arm on one CUDA GPU."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

if os.environ.get("TF_USE_LEGACY_KERAS") != "1":
    raise RuntimeError("Set TF_USE_LEGACY_KERAS=1 before starting this runner")
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    raise RuntimeError("Set CUDA_VISIBLE_DEVICES to exactly one GPU before starting")

import numpy as np
import tensorflow as tf

from protocol import (
    ARMS,
    ARM_CONFIGS,
    ALLOCATED_PARAMETER_COUNT,
    CELL,
    HIDDEN_UNITS,
    LATTICE_SIZE,
    LEARNING_RATE,
    SAMPLES,
    SEED,
    STEPS,
    experiment_protocol,
)


PROJECT = Path(__file__).resolve().parent
ORIGINAL = PROJECT.parents[1]
SOURCE = PROJECT / "source"
SOURCE_FILENAMES = (
    "RNN.py",
    "train.py",
    "energy.py",
    "interactions.py",
    "logger.py",
    "symmetries.py",
    "utils.py",
)
FIELDNAMES = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "temperature",
    "learning_rate",
    "step_seconds",
    "cumulative_training_seconds",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--initialization-manifest", type=Path, required=True)
    return parser.parse_args()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_dependencies():
    dependencies = {}
    for filename in SOURCE_FILENAMES:
        original = ORIGINAL / filename
        copied = SOURCE / filename
        original_hash = sha256(original)
        copied_hash = sha256(copied)
        intentionally_modified = filename in {"RNN.py", "train.py"}
        if not intentionally_modified and original_hash != copied_hash:
            raise RuntimeError(f"preserved source copy differs from original: {filename}")
        dependencies[filename] = {
            "sha256": copied_hash,
            "original": str(original),
            "isolated_copy": str(copied),
            "byte_identical": original_hash == copied_hash,
            "intentionally_modified": intentionally_modified,
        }
    for filename in ("protocol.py", "prepare_initialization.py", "run_experiment.py"):
        path = PROJECT / filename
        dependencies[f"experiment/{filename}"] = {
            "sha256": sha256(path),
            "path": str(path),
            "intentionally_modified": True,
        }
    return dependencies


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def nvidia_smi_snapshot():
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def configure_gpu():
    physical_gpus = tf.config.list_physical_devices("GPU")
    if len(physical_gpus) != 1:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must expose exactly one GPU; "
            f"TensorFlow found {physical_gpus}"
        )
    tf.config.experimental.set_memory_growth(physical_gpus[0], True)
    details = tf.config.experimental.get_device_details(physical_gpus[0])
    logical_gpus = tf.config.list_logical_devices("GPU")
    if len(logical_gpus) != 1:
        raise RuntimeError(f"expected one logical GPU, found {logical_gpus}")
    with tf.device("/GPU:0"):
        probe = tf.matmul(tf.ones((1024, 1024)), tf.ones((1024, 1024)))
    probe_sum = float(tf.reduce_sum(probe).numpy())
    if "GPU:0" not in probe.device:
        raise RuntimeError(f"CUDA probe was not placed on a GPU: {probe.device}")
    return {
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "physical_gpus": [device.name for device in physical_gpus],
        "logical_gpus": [device.name for device in logical_gpus],
        "gpu_details": json_safe(details),
        "gpu_probe_device": probe.device,
        "gpu_probe_sum": probe_sum,
        "tensorflow_build_info": json_safe(tf.sysconfig.get_build_info()),
    }


def git_head():
    completed = subprocess.run(
        ["git", "-C", str(ORIGINAL.parent), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def trainable_variables(model):
    variables = list(model.rnn.trainable_variables) + list(model.dense.trainable_variables)
    variables += list(model.dense_phase.trainable_variables)
    return variables


def tensor_correlation(left, right):
    left_flat = tf.reshape(left, (-1,)).numpy()
    right_flat = tf.reshape(right, (-1,)).numpy()
    return float(np.corrcoef(left_flat, right_flat)[0, 1])


def raw_training_rows(raw_path):
    mean_energy = np.load(raw_path / "meanEnergy.npy")
    real_variance = np.load(raw_path / "RE_varEnergy.npy")
    costs = np.load(raw_path / "cost.npy")
    temperatures = np.load(raw_path / "temperatures.npy")
    timing = np.load(raw_path / "time_per_step.npy")
    lengths = {
        len(mean_energy),
        len(real_variance),
        len(costs),
        len(temperatures),
        len(timing),
    }
    if lengths != {STEPS}:
        raise RuntimeError(f"expected {STEPS} complete rows, found lengths {lengths}")
    if timing.shape != (STEPS, 2):
        raise RuntimeError(f"unexpected timing array shape {timing.shape}")
    cumulative = 0.0
    rows = []
    for index in range(STEPS):
        step_seconds = float(timing[index, 0])
        cumulative += step_seconds
        rows.append(
            {
                "step": index + 1,
                "energy_per_site": float(np.real(mean_energy[index])) / (LATTICE_SIZE**2),
                "energy_std_per_site": float(np.sqrt(real_variance[index])) / (LATTICE_SIZE**2),
                "energy_imaginary_per_site": float(np.imag(mean_energy[index])) / (LATTICE_SIZE**2),
                "loss": float(np.real(costs[index])),
                "temperature": float(np.real(temperatures[index])),
                "learning_rate": LEARNING_RATE,
                "step_seconds": step_seconds,
                "cumulative_training_seconds": cumulative,
            }
        )
    values = np.asarray([[row[field] for field in FIELDNAMES[1:]] for row in rows])
    if not np.all(np.isfinite(values)):
        raise RuntimeError("non-finite value found in completed training rows")
    return rows, timing


def main():
    args = parse_args()
    arm_config = ARM_CONFIGS[args.arm]
    initialization_metadata = json.loads(args.initialization_manifest.read_text())
    if initialization_metadata["seed"] != SEED:
        raise RuntimeError("initialization seed does not match the locked protocol")
    if initialization_metadata["snapshot_sha256"] != sha256(args.initialization):
        raise RuntimeError("initialization snapshot hash mismatch")
    if not initialization_metadata["candidate_update_kernel_exact_equal"]:
        raise RuntimeError("Moss candidate/update initialization is not exactly tied")
    if not initialization_metadata["candidate_update_bias_exact_equal"]:
        raise RuntimeError("Moss candidate/update bias initialization is not exactly tied")
    args.output.mkdir(parents=True, exist_ok=False)
    wall_started = time.perf_counter()
    started_at = datetime.now().astimezone()
    gpu = configure_gpu()
    smi_before = nvidia_smi_snapshot()
    dependencies = source_dependencies()
    sys.path.insert(0, str(SOURCE))
    from train import train_
    from utils import LRSchedule_constant, data_saver, get_train_method

    strategy = tf.distribute.OneDeviceStrategy("/GPU:0")
    config = {
        "seed": SEED,
        "Hamiltonian": "AFHeisenberg",
        "boundary_condition": "periodic",
        "RNN_cell": CELL,
        "Apply_MS": False,
        "Nx": LATTICE_SIZE,
        "Ny": LATTICE_SIZE,
        "units": HIDDEN_UNITS,
        "use_complex": True,
        "num_samples": SAMPLES,
        "chunk_size": None,
        "lr": LRSchedule_constant(LEARNING_RATE),
        "gradient_clip": True,
        "kernel_initializer": "glorot_uniform",
        "factorial_reset_alpha": arm_config["reset_alpha"],
        "factorial_initialization_mode": arm_config["initialization_mode"],
        "factorial_initialization_path": str(args.initialization.resolve()),
        "tf_dtype": tf.float32,
        "Tmax": 0.0,
        "num_warmup_steps": 0,
        "num_annealing_steps": 0,
        "num_equilibrium_steps": 1,
        "num_training_steps": STEPS,
        "h_symmetries": False,
        "l_symmetries": False,
        "spin_parity": False,
        "CKPT": True,
        "WRITE": True,
        "PRINT": True,
        "TRAIN": True,
        "experiment_name": f"moss_reset_init_factorial_{args.arm}_seed{SEED}",
        "data_path_prepend": str(args.output / "raw"),
        "scale": 1.0,
        "rate": 0.0,
        "strategy": strategy,
        "task_id": 0,
    }
    train_method = get_train_method(0.0, False, False)
    raw_path = Path(
        data_saver(
            config,
            train_method,
            LATTICE_SIZE**2,
            data_path_prepend=config["data_path_prepend"],
            task_id=-1,
        )
    )
    protocol = experiment_protocol(dependencies, args.arm, initialization_metadata)
    protocol.update(
        {
            "started_at": started_at.isoformat(),
            "command": sys.argv,
            "python_version": sys.version.split()[0],
            "tensorflow_version": tf.__version__,
            "tf_use_legacy_keras": os.environ["TF_USE_LEGACY_KERAS"],
            "source_repo_git_head": git_head(),
            "raw_result_path": str(raw_path),
            "nvidia_smi_before": smi_before,
            **gpu,
        }
    )
    with (args.output / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)
    print(
        "RUN_START "
        f"arm={args.arm} cell={CELL} L={LATTICE_SIZE} "
        f"H={HIDDEN_UNITS} samples={SAMPLES} steps={STEPS} "
        f"lr={LEARNING_RATE} seed={SEED} "
        f"reset_alpha={arm_config['reset_alpha']} "
        f"initialization={arm_config['initialization_mode']} "
        f"expected_parameters={ALLOCATED_PARAMETER_COUNT} gpu={gpu['gpu_details']}",
        flush=True,
    )
    train_call_started = time.perf_counter()
    model, _, _ = train_(config)
    train_call_wall_seconds = time.perf_counter() - train_call_started
    rows, timing = raw_training_rows(raw_path)
    with (args.output / "training.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    variables = trainable_variables(model)
    parameter_count = int(sum(np.prod(variable.shape) for variable in variables))
    if parameter_count != ALLOCATED_PARAMETER_COUNT:
        raise RuntimeError(
            f"expected {ALLOCATED_PARAMETER_COUNT} trainable parameters, "
            f"found {parameter_count}"
        )
    nontrainable_count = int(
        sum(np.prod(variable.shape) for variable in model.rnn.non_trainable_variables)
    )
    if nontrainable_count != 0:
        raise RuntimeError(
            f"expected 0 nontrainable parameters, found {nontrainable_count}"
        )
    energies = np.asarray([row["energy_per_site"] for row in rows], dtype=np.float64)
    step_seconds = timing[:, 0].astype(np.float64)
    result = {
        **protocol,
        "parameter_count": parameter_count,
        "nontrainable_count": nontrainable_count,
        "training_rows": len(rows),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "recorded_step_seconds": float(np.sum(step_seconds)),
        "train_call_wall_seconds": float(train_call_wall_seconds),
        "first_step_seconds": float(step_seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(step_seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(step_seconds[1:])),
        "post_trace_steps_per_second": float(1.0 / np.mean(step_seconds[1:])),
        "wall_seconds": float(time.perf_counter() - wall_started),
        "finished_at": datetime.now().astimezone().isoformat(),
        "nvidia_smi_after": nvidia_smi_snapshot(),
        "trainable_variables": [
            {
                "name": variable.name,
                "shape": list(variable.shape),
                "parameters": int(np.prod(variable.shape)),
                "device": variable.device,
            }
            for variable in variables
        ],
        "checkpoint_directory": str(raw_path),
        "final_candidate_update_kernel_correlation": tensor_correlation(
            model.rnn.Wcandidate,
            model.rnn.Wupdate,
        ),
        "final_candidate_update_bias_correlation": tensor_correlation(
            model.rnn.bcandidate,
            model.rnn.bupdate,
        ),
        "final_candidate_update_kernel_difference_norm": float(
            tf.linalg.global_norm([model.rnn.Wcandidate - model.rnn.Wupdate]).numpy()
        ),
        "final_reset_kernel_norm": float(
            tf.linalg.global_norm([model.rnn.Wreset]).numpy()
        ),
        "final_reset_bias_norm": float(
            tf.linalg.global_norm([model.rnn.breset]).numpy()
        ),
    }
    with (args.output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)
    print(
        "RUN_DONE "
        f"arm={args.arm} final={result['final_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f}@{result['best_energy_step']} "
        f"last10={result['last_10_mean_energy_per_site']:.8f} "
        f"recorded_steps_s={result['recorded_step_seconds']:.3f} "
        f"train_call_s={result['train_call_wall_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
