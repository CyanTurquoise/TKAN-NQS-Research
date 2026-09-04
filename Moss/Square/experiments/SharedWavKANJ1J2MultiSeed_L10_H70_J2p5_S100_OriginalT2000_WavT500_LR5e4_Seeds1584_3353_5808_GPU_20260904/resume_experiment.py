"""Resume one interrupted J1-J2 arm from its exact Moss checkpoint/logger."""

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

from initialization import (
    assign_paired_initialization,
    file_sha256,
    manifest_path,
    snapshot_path,
)
from j1j2_energy import get_legacy_train_compatible_J1J2_energy
from protocol import (
    ARMS,
    ARM_CONFIGS,
    HIDDEN_UNITS,
    LATTICE_SIZE,
    LEARNING_RATE,
    SAMPLES,
    SEEDS,
    experiment_protocol,
    steps_for_arm,
)


PROJECT = Path(__file__).resolve().parent
ORIGINAL = PROJECT.parents[1]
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
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initialization", type=Path)
    return parser.parse_args()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_dependencies(arm):
    source = PROJECT / ARM_CONFIGS[arm]["source_directory"]
    dependencies = {}
    for filename in SOURCE_FILENAMES:
        original = ORIGINAL / filename
        copied = source / filename
        original_hash = sha256(original)
        copied_hash = sha256(copied)
        intentionally_modified = filename == "RNN.py" and arm != ARMS[0]
        if not intentionally_modified and original_hash != copied_hash:
            raise RuntimeError(
                f"preserved source differs from original for {arm}: {filename}"
            )
        dependencies[f"{arm}/{filename}"] = {
            "sha256": copied_hash,
            "original": str(original),
            "isolated_copy": str(copied),
            "byte_identical": original_hash == copied_hash,
            "intentionally_modified": intentionally_modified,
        }
    wavkan_path = source / "wavkan.py"
    if arm == ARMS[0]:
        if wavkan_path.exists():
            raise RuntimeError("original control must not contain wavkan.py")
    else:
        dependencies[f"{arm}/wavkan.py"] = {
            "sha256": sha256(wavkan_path),
            "path": str(wavkan_path),
            "intentionally_modified": True,
        }
    for filename in (
        "initialization.py",
        "prepare_initializations.py",
        "preflight_production.py",
        "protocol.py",
        "run_experiment.py",
        "run_all.py",
        "resume_experiment.py",
        "analyze_results.py",
        "j1j2_energy.py",
        "seed-selection.json",
    ):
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
    variables = list(model.rnn.trainable_variables)
    variables += list(model.dense.trainable_variables)
    variables += list(model.dense_phase.trainable_variables)
    return variables


def raw_training_rows(raw_path, expected_steps):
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
    if lengths != {expected_steps}:
        raise RuntimeError(
            f"expected {expected_steps} complete rows, found lengths {lengths}"
        )
    if timing.shape != (expected_steps, 2):
        raise RuntimeError(f"unexpected timing array shape {timing.shape}")
    cumulative = 0.0
    rows = []
    for index in range(expected_steps):
        step_seconds = float(timing[index, 0])
        cumulative += step_seconds
        rows.append(
            {
                "step": index + 1,
                "energy_per_site": float(np.real(mean_energy[index]))
                / (LATTICE_SIZE**2),
                "energy_std_per_site": float(np.sqrt(real_variance[index]))
                / (LATTICE_SIZE**2),
                "energy_imaginary_per_site": float(np.imag(mean_energy[index]))
                / (LATTICE_SIZE**2),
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


def wavkan_final_summary(model):
    for attribute in ("W_wavkan", "Wg_wavkan", "Wmerge_wavkan"):
        if hasattr(model.rnn, attribute):
            layer = getattr(model.rnn, attribute)
            scale = layer.scale.numpy()
            translation = layer.translation.numpy()
            weight = layer.wavelet_weights.numpy()
            return {
                "attribute": attribute,
                "scale_min": float(np.min(scale)),
                "scale_max": float(np.max(scale)),
                "scale_min_abs": float(np.min(np.abs(scale))),
                "translation_min": float(np.min(translation)),
                "translation_max": float(np.max(translation)),
                "wavelet_weight_l2": float(np.linalg.norm(weight)),
            }
    return None


def main():
    args = parse_args()
    args.output = args.output.resolve()
    arm_config = ARM_CONFIGS[args.arm]
    expected_steps = steps_for_arm(args.arm)
    selected_snapshot = Path(
        args.initialization or snapshot_path(args.seed)
    ).resolve()
    if not args.output.is_dir():
        raise FileNotFoundError(f"resume output directory does not exist: {args.output}")
    if (args.output / "result.json").exists() or (args.output / "training.csv").exists():
        raise FileExistsError("resume target already has completed summary artifacts")
    if not (args.output / "protocol.json").is_file():
        raise FileNotFoundError("resume target has no protocol.json")
    wall_started = time.perf_counter()
    started_at = datetime.now().astimezone()
    gpu = configure_gpu()
    smi_before = nvidia_smi_snapshot()
    dependencies = source_dependencies(args.arm)
    source = PROJECT / arm_config["source_directory"]
    sys.path.insert(0, str(source))
    import train as train_module
    from RNN import periodic_cMDRNNWavefunction as base_periodic_wavefunction
    from utils import LRSchedule_constant, data_saver, get_train_method

    train_module.get_Heisenberg_Energy_Vectorized_square = (
        get_legacy_train_compatible_J1J2_energy
    )

    initialization_state = {}

    def initialized_periodic_wavefunction(*constructor_args, **constructor_kwargs):
        model = base_periodic_wavefunction(*constructor_args, **constructor_kwargs)
        num_sites = (
            int(constructor_kwargs["systemsize_x"])
            * int(constructor_kwargs["systemsize_y"])
        )
        build_samples = tf.zeros((2, num_sites), dtype=constructor_kwargs["tf_dtype"])
        model.log_probsamps(build_samples, symmetrize=False, parity=False)
        initialization_state.update(
            assign_paired_initialization(
                model, args.arm, args.seed, selected_snapshot
            )
        )
        recorded_initialization = json.loads(
            (args.output / "initialization.json").read_text()
        )
        if initialization_state != recorded_initialization:
            raise RuntimeError("resume initialization differs from the original run")
        tf.random.set_seed(args.seed)
        return model

    train_module.periodic_cMDRNNWavefunction = initialized_periodic_wavefunction
    strategy = tf.distribute.OneDeviceStrategy("/GPU:0")
    config = {
        "seed": args.seed,
        "Hamiltonian": "AFHeisenberg",
        "boundary_condition": "periodic",
        "RNN_cell": "MDPeriodic",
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
        "tf_dtype": tf.float32,
        "Tmax": 0.0,
        "num_warmup_steps": 0,
        "num_annealing_steps": 0,
        "num_equilibrium_steps": 1,
        "num_training_steps": expected_steps,
        "h_symmetries": False,
        "l_symmetries": False,
        "spin_parity": False,
        "CKPT": True,
        "WRITE": True,
        "PRINT": True,
        "TRAIN": True,
        "experiment_name": (
            f"moss_shared_wavkan_j1j2_j2p5_multiseed_"
            f"{args.arm}_seed{args.seed}"
        ),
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
    checkpoint_before_resume = tf.train.latest_checkpoint(str(raw_path))
    if checkpoint_before_resume is None:
        raise FileNotFoundError("resume target has no TensorFlow checkpoint")
    mean_energy_path = raw_path / "meanEnergy.npy"
    if not mean_energy_path.is_file():
        raise FileNotFoundError("resume target has no saved logger rows")
    rows_before_resume = int(len(np.load(mean_energy_path)))
    if not 0 < rows_before_resume < expected_steps:
        raise RuntimeError(
            f"resume requires 1..{expected_steps - 1} saved rows, "
            f"found {rows_before_resume}"
        )
    selected_manifest = manifest_path(args.seed).resolve()
    canonical_manifest = json.loads(selected_manifest.read_text())
    initialization_metadata = {
        "seed": args.seed,
        "snapshot": str(selected_snapshot),
        "snapshot_sha256": file_sha256(selected_snapshot),
        "manifest": str(selected_manifest),
        "manifest_sha256": file_sha256(selected_manifest),
        "original_rnn_sha256": canonical_manifest["original_rnn_sha256"],
        "candidate_update_kernel_exact_equal": canonical_manifest[
            "candidate_update_kernel_exact_equal"
        ],
        "retained_tensor_pairing": (
            "bitwise assignment from the same seed-specific original-Moss snapshot "
            "before preflight sampling"
        ),
        "wavkan_pairing": (
            "candidate and update use identical seed-specific wavelet amplitudes; "
            "all WavKAN arms use the same run-seed-derived initializer rule"
        ),
    }
    protocol = json.loads((args.output / "protocol.json").read_text())
    expected_protocol = experiment_protocol(
        dependencies, args.arm, args.seed, initialization_metadata
    )
    for key, value in expected_protocol.items():
        if protocol.get(key) != value:
            raise RuntimeError(f"resume protocol mismatch for {key}")
    if protocol["raw_result_path"] != str(raw_path):
        raise RuntimeError("resume raw-result path differs from the original run")
    print(
        "RESUME_START "
        f"arm={args.arm} replacement={arm_config['replacement']} "
        "hamiltonian=J1J2 J1=1.0 J2=0.5 bonds=400 "
        f"L={LATTICE_SIZE} H={HIDDEN_UNITS} samples={SAMPLES} "
        f"steps={expected_steps} lr={LEARNING_RATE} seed={args.seed} chunk_size=None "
        f"expected_parameters={arm_config['parameter_count']} gpu={gpu['gpu_details']}",
        flush=True,
    )
    train_call_started = time.perf_counter()
    model, _, _ = train_module.train_(config)
    train_call_wall_seconds = time.perf_counter() - train_call_started
    rows, timing = raw_training_rows(raw_path, expected_steps)
    with (args.output / "training.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    variables = trainable_variables(model)
    parameter_count = int(sum(np.prod(variable.shape) for variable in variables))
    if parameter_count != arm_config["parameter_count"]:
        raise RuntimeError(
            f"expected {arm_config['parameter_count']} trainable parameters, "
            f"found {parameter_count}"
        )
    nontrainable_count = int(
        sum(np.prod(variable.shape) for variable in model.rnn.non_trainable_variables)
    )
    if nontrainable_count != arm_config["nontrainable_count"]:
        raise RuntimeError(
            f"expected {arm_config['nontrainable_count']} nontrainables, "
            f"found {nontrainable_count}"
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
        "resumed_from_checkpoint": True,
        "resume_checkpoint": checkpoint_before_resume,
        "rows_before_resume": rows_before_resume,
        "resume_start_step": rows_before_resume + 1,
        "resume_started_at": started_at.isoformat(),
        "resume_command": sys.argv,
        "resume_gpu": gpu,
        "resume_nvidia_smi_before": smi_before,
        "resume_runner": str(Path(__file__).resolve()),
        "resume_runner_sha256": sha256(Path(__file__)),
        "finished_at": datetime.now().astimezone().isoformat(),
        "nvidia_smi_after": nvidia_smi_snapshot(),
        "wavkan_final": wavkan_final_summary(model),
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
    }
    with (args.output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)
    print(
        "RESUME_DONE "
        f"arm={args.arm} final={result['final_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f}@{result['best_energy_step']} "
        f"last10={result['last_10_mean_energy_per_site']:.8f} "
        f"recorded_steps_s={result['recorded_step_seconds']:.3f} "
        f"train_call_s={result['train_call_wall_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
