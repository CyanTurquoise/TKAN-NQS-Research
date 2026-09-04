"""Fresh checkpoint evaluation for one initialization-package sequence arm."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("TF_USE_LEGACY_KERAS") != "1":
    raise RuntimeError("Set TF_USE_LEGACY_KERAS=1 before evaluation")
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    raise RuntimeError("Set CUDA_VISIBLE_DEVICES to exactly one GPU before evaluation")

import numpy as np
import tensorflow as tf

from protocol import (
    ARMS,
    ARM_CONFIGS,
    CELL,
    HIDDEN_UNITS,
    LATTICE_SIZE,
    LEARNING_RATE,
    SEED,
    STEPS,
)


PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT / "source"
sys.path.insert(0, str(SOURCE))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=2_000)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=1901)
    return parser.parse_args()


def configure_gpu():
    physical = tf.config.list_physical_devices("GPU")
    if len(physical) != 1:
        raise RuntimeError(f"expected exactly one visible GPU, found {physical}")
    tf.config.experimental.set_memory_growth(physical[0], True)
    logical = tf.config.list_logical_devices("GPU")
    if len(logical) != 1:
        raise RuntimeError(f"expected exactly one logical GPU, found {logical}")


def model_config(args, strategy):
    arm = ARM_CONFIGS[args.arm]
    return {
        "seed": SEED,
        "Hamiltonian": "AFHeisenberg",
        "boundary_condition": "periodic",
        "RNN_cell": CELL,
        "Apply_MS": False,
        "Nx": LATTICE_SIZE,
        "Ny": LATTICE_SIZE,
        "units": HIDDEN_UNITS,
        "use_complex": True,
        "num_samples": args.chunk_size,
        "chunk_size": None,
        "lr": None,
        "gradient_clip": True,
        "kernel_initializer": "glorot_uniform",
        "factorial_reset_alpha": 1.0,
        "factorial_initialization_mode": "independent",
        "factorial_initialization_path": str(args.initialization.resolve()),
        "initialization_package_stage": arm["package_stage"],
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
        "WRITE": False,
        "PRINT": True,
        "TRAIN": False,
        "experiment_name": f"moss_init_package_sequence_{args.arm}_seed{SEED}",
        "data_path_prepend": str(args.run_dir / "raw"),
        "scale": 1.0,
        "rate": 0.0,
        "strategy": strategy,
        "task_id": 0,
    }


def energy_components(model, samples, original_logpsi, interactions):
    num_spins = samples.shape[1]
    matrix_np = np.zeros((len(interactions), num_spins), dtype=np.float32)
    for index, (left, right) in enumerate(interactions):
        matrix_np[index, left] = -1.0
        matrix_np[index, right] = -1.0
    matrix = tf.constant(matrix_np, tf.float32)
    diagonal = tf.reduce_sum(
        tf.math.abs(matrix @ (2.0 * tf.transpose(samples) - 1.0)) - 1.0,
        axis=0,
    )
    tiled = tf.repeat(samples[:, :, None], len(interactions), axis=2)
    flipped = tf.math.mod(tiled + tf.transpose(matrix)[None, :, :], 2.0)
    difference = flipped - tiled
    signs = tf.math.abs(tf.reduce_sum(difference, axis=1)) - 1.0
    flipped = tf.transpose(flipped, perm=(0, 2, 1))
    _, flipped_logpsi = model.log_probsamps(
        tf.reshape(flipped, (-1, num_spins)),
        symmetrize=False,
        parity=False,
    )
    ratio = tf.exp(
        tf.reshape(flipped_logpsi, (-1, len(interactions)))
        - original_logpsi[:, None]
    )
    off_diagonal = 0.25 * (
        tf.reduce_sum(ratio, axis=1)
        - tf.reduce_sum(tf.cast(signs, tf.complex64) * ratio, axis=1)
    )
    diagonal = tf.cast(0.25 * diagonal, tf.complex64)
    return diagonal, off_diagonal, diagonal + off_diagonal


def gate_arrays(model, samples):
    count = samples.shape[0]
    reshaped = tf.reshape(tf.cast(samples, tf.int32), (count, model.Ny, model.Nx))
    transposed = tf.transpose(reshaped, perm=(1, 2, 0))
    states = {}
    inputs = {}
    for ny in range(-2, model.Ny):
        for nx in range(-2, model.Nx + 2):
            states[f"{nx}{ny}"] = model.rnn.get_initial_state(
                batch_size=count,
                dtype=model.tf_dtype,
            )
            inputs[f"{nx}{ny}"] = tf.zeros((count, 2), model.tf_dtype)
    raw_reset = []
    effective_reset = []
    attenuation = []
    update_preactivation = []
    candidate_preactivation = []
    for ny in range(model.Ny):
        x_order = range(model.Nx) if ny % 2 == 0 else range(model.Nx - 1, -1, -1)
        for nx in x_order:
            horizontal = nx - 1 if ny % 2 == 0 else nx + 1
            periodic_horizontal = (nx + 1) % model.Nx if ny % 2 == 0 else (nx - 1) % model.Nx
            neighbor_inputs = (
                inputs[f"{horizontal}{ny}"],
                inputs[f"{nx}{ny - 1}"],
                inputs[f"{periodic_horizontal}{ny}"],
                inputs[f"{nx}{(ny + 1) % model.Ny}"],
            )
            neighbor_states = (
                states[f"{horizontal}{ny}"],
                states[f"{nx}{ny - 1}"],
                states[f"{periodic_horizontal}{ny}"],
                states[f"{nx}{(ny + 1) % model.Ny}"],
            )
            components = model.rnn.components(neighbor_inputs, neighbor_states)
            states[f"{nx}{ny}"] = components["new_state"]
            raw_reset.append(components["reset"])
            effective_reset.append(components["effective_reset"])
            update_preactivation.append(components["update_preactivation"])
            candidate_preactivation.append(components["candidate_preactivation"])
            state_norm = tf.norm(components["state_context"], axis=1)
            reset_norm = tf.norm(components["reset_state_context"], axis=1)
            attenuation.append(tf.where(state_norm > 0.0, reset_norm / state_norm, tf.ones_like(state_norm)))
            selected = transposed[nx, ny]
            inputs[f"{nx}{ny}"] = tf.one_hot(selected, 2, dtype=model.tf_dtype)
    return {
        "raw_reset": tf.reshape(tf.stack(raw_reset), (-1,)).numpy(),
        "effective_reset": tf.reshape(tf.stack(effective_reset), (-1,)).numpy(),
        "attenuation": tf.reshape(tf.stack(attenuation), (-1,)).numpy(),
        "update_preactivation": tf.reshape(tf.stack(update_preactivation), (-1,)).numpy(),
        "candidate_preactivation": tf.reshape(tf.stack(candidate_preactivation), (-1,)).numpy(),
    }


def quantile_summary(values, prefix):
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_q05": float(np.quantile(values, 0.05)),
        f"{prefix}_q50": float(np.quantile(values, 0.50)),
        f"{prefix}_q95": float(np.quantile(values, 0.95)),
    }


def support_summary(samples):
    samples = samples.astype(np.int8)
    pattern = np.fromfunction(
        lambda y, x: (x + y) % 2,
        (LATTICE_SIZE, LATTICE_SIZE),
        dtype=int,
    ).astype(np.int8).reshape(-1)
    inverse = 1 - pattern
    distance = np.minimum(
        np.sum(samples != pattern, axis=1),
        np.sum(samples != inverse, axis=1),
    )
    spins = 2 * samples - 1
    staggered = np.abs(np.mean(spins * (2 * pattern - 1), axis=1))
    _, counts = np.unique(samples, axis=0, return_counts=True)
    probabilities = counts / len(samples)
    effective_support = 1.0 / np.sum(probabilities ** 2)
    return {
        "exact_neel_fraction": float(np.mean(distance == 0)),
        "mean_hamming_distance_to_nearest_neel": float(np.mean(distance)),
        "mean_abs_staggered_magnetization": float(np.mean(staggered)),
        "unique_configuration_count": int(len(counts)),
        "unique_fraction": float(len(counts) / len(samples)),
        "collision_effective_support": float(effective_support),
        "collision_effective_support_fraction": float(effective_support / len(samples)),
    }


def gradient_summary(model, samples, local_energy):
    variables = list(model.rnn.trainable_variables) + list(model.dense.trainable_variables)
    variables += list(model.dense_phase.trainable_variables)
    with tf.GradientTape() as tape:
        _, logpsi = model.log_probsamps(samples, False, False)
        cost = 2.0 * tf.math.real(
            tf.reduce_mean(tf.math.conj(logpsi) * local_energy)
            - tf.reduce_mean(tf.math.conj(logpsi)) * tf.reduce_mean(local_energy)
        )
    gradients = tape.gradient(cost, variables)
    flattened = tf.concat([tf.reshape(item, (-1,)) for item in gradients], axis=0)
    clipped = [tf.clip_by_value(item, -10.0, 10.0) for item in gradients]
    groups = {}
    for label in ("candidate", "update", "reset", "merge", "dense"):
        selected = [
            gradient
            for variable, gradient in zip(variables, gradients)
            if label in variable.name.lower()
        ]
        groups[f"gradient_{label}_global_norm"] = (
            float(tf.linalg.global_norm(selected)) if selected else 0.0
        )
    return {
        "vmc_cost": float(cost.numpy()),
        "raw_gradient_global_norm": float(tf.linalg.global_norm(gradients)),
        "clipped_gradient_global_norm": float(tf.linalg.global_norm(clipped)),
        "raw_gradient_max_abs": float(tf.reduce_max(tf.abs(flattened))),
        "gradient_fraction_abs_above_10": float(tf.reduce_mean(tf.cast(tf.abs(flattened) > 10.0, tf.float32))),
        **groups,
    }


def main():
    args = parse_args()
    if args.samples % args.chunk_size != 0:
        raise ValueError("evaluation samples must be divisible by chunk size")
    output = args.run_dir / "evaluation"
    output.mkdir(parents=True, exist_ok=False)
    configure_gpu()
    from interactions import buildlattice_square
    from train import train_
    from utils import LRSchedule_constant

    strategy = tf.distribute.OneDeviceStrategy("/GPU:0")
    config = model_config(args, strategy)
    config["lr"] = LRSchedule_constant(LEARNING_RATE)
    started = time.perf_counter()
    model, _, _ = train_(config)
    tf.random.set_seed(args.eval_seed)
    interactions = buildlattice_square(LATTICE_SIZE, LATTICE_SIZE, bc="periodic")
    sample_chunks = []
    diagonal_chunks = []
    off_diagonal_chunks = []
    total_chunks = []
    for _ in range(args.samples // args.chunk_size):
        samples = model.sample(args.chunk_size)
        _, logpsi = model.log_probsamps(samples, False, False)
        diagonal, off_diagonal, total = energy_components(model, samples, logpsi, interactions)
        sample_chunks.append(samples.numpy())
        diagonal_chunks.append(diagonal.numpy())
        off_diagonal_chunks.append(off_diagonal.numpy())
        total_chunks.append(total.numpy())
    samples = np.concatenate(sample_chunks, axis=0)
    diagonal = np.concatenate(diagonal_chunks)
    off_diagonal = np.concatenate(off_diagonal_chunks)
    total = np.concatenate(total_chunks)
    gate = gate_arrays(model, tf.constant(samples[:200], tf.float32))
    total_per_site = np.real(total) / (LATTICE_SIZE ** 2)
    summary = {
        "arm": args.arm,
        "training_seed": SEED,
        "evaluation_seed": args.eval_seed,
        "evaluation_samples": args.samples,
        "evaluation_chunk_size": args.chunk_size,
        "chunks_are_replicates": False,
        "total_energy_per_site_mean": float(np.mean(total_per_site)),
        "total_energy_per_site_mc_se": float(np.std(total_per_site, ddof=1) / np.sqrt(args.samples)),
        "total_energy_per_site_variance": float(np.var(total_per_site, ddof=1)),
        "total_energy_per_site_imaginary_mean": float(np.mean(np.imag(total)) / (LATTICE_SIZE ** 2)),
        "diagonal_energy_per_site_mean": float(np.mean(np.real(diagonal)) / (LATTICE_SIZE ** 2)),
        "off_diagonal_energy_per_site_mean": float(np.mean(np.real(off_diagonal)) / (LATTICE_SIZE ** 2)),
        "candidate_update_weight_correlation": float(
            np.corrcoef(
                model.rnn.Wcandidate.numpy().reshape(-1),
                model.rnn.Wupdate.numpy().reshape(-1),
            )[0, 1]
        ),
        "candidate_update_preactivation_correlation": float(
            np.corrcoef(gate["candidate_preactivation"], gate["update_preactivation"])[0, 1]
        ),
        "reset_fraction_below_005": float(np.mean(gate["raw_reset"] < 0.05)),
        "reset_fraction_above_095": float(np.mean(gate["raw_reset"] > 0.95)),
        "evaluation_seconds": float(time.perf_counter() - started),
        **quantile_summary(gate["raw_reset"], "reset"),
        **quantile_summary(gate["effective_reset"], "effective_reset"),
        **quantile_summary(gate["attenuation"], "state_attenuation"),
        **support_summary(samples),
        **gradient_summary(
            model,
            tf.constant(samples[:args.chunk_size], tf.float32),
            tf.stop_gradient(tf.constant(total[:args.chunk_size])),
        ),
    }
    np.save(output / "samples.npy", samples)
    np.savez(
        output / "local-energy-components.npz",
        diagonal=diagonal,
        off_diagonal=off_diagonal,
        total=total,
    )
    (output / "evaluation.json").write_text(json.dumps(summary, indent=2))
    print(
        f"EVALUATION_DONE arm={args.arm} "
        f"energy={summary['total_energy_per_site_mean']:.8f} "
        f"se={summary['total_energy_per_site_mc_se']:.8f} "
        f"neel={summary['exact_neel_fraction']:.6f}"
    )


if __name__ == "__main__":
    main()
