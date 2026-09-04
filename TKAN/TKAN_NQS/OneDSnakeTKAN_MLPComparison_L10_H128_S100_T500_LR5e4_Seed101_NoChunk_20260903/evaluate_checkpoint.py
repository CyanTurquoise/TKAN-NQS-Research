"""Fresh unchunked evaluation for one TKAN_NQS branch arm."""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
PACKAGE_ROOT = PROJECT.parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PACKAGE_ROOT))

from model import (  # noqa: E402
    ARMS,
    KAN_ARM,
    MLP_ARM,
    build_model,
    pair_shared_initialization,
)
from physics import BarePeriodicHeisenbergHamiltonian  # noqa: E402
from protocol import (  # noqa: E402
    EVALUATION_SAMPLES,
    EVALUATION_SEED,
    EXPECTED_PARAMETER_COUNT,
    LATTICE_SIZE,
    SEED,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def configure_gpu():
    cuda_visible_devices = os.environ["CUDA_VISIBLE_DEVICES"]
    physical_gpus = tf.config.list_physical_devices("GPU")
    gpu = physical_gpus[0]
    tf.config.experimental.set_memory_growth(gpu, True)
    with tf.device("/GPU:0"):
        probe = tf.matmul(tf.ones((512, 512)), tf.ones((512, 512)))
    return {
        "cuda_visible_devices": cuda_visible_devices,
        "visible_physical_gpus": [device.name for device in physical_gpus],
        "gpu_probe_device": probe.device,
        "gpu_probe_sum": float(tf.reduce_sum(probe).numpy()),
    }


@tf.function
def conditional_logits(model, samples):
    samples = tf.cast(samples, tf.int32)
    snake_samples = tf.gather(samples, model.scan_indices, axis=1)
    batch_size = tf.shape(samples)[0]
    previous_spin = tf.zeros((batch_size, 2), tf.float32)
    hidden, cell_state, branch_state = model._zero_states(batch_size)
    logits = tf.TensorArray(tf.float32, size=model.num_spins)

    def body(index, previous_spin, hidden, cell_state, branch_state, logits):
        hidden, new_states = model.cell(
            previous_spin,
            [hidden, cell_state, branch_state],
            training=False,
        )
        logits = logits.write(index, model.readout(hidden))
        spin = snake_samples[:, index]
        previous_spin = tf.one_hot(spin, 2, dtype=tf.float32)
        return (
            index + 1,
            previous_spin,
            new_states[0],
            new_states[1],
            new_states[2],
            logits,
        )

    _, _, _, _, _, logits = tf.while_loop(
        lambda index, *_: index < model.num_spins,
        body,
        (
            tf.constant(0),
            previous_spin,
            hidden,
            cell_state,
            branch_state,
            logits,
        ),
    )
    return tf.transpose(logits.stack(), (1, 0, 2))


def sample_mean_se(values):
    values = np.asarray(values, np.float64)
    return float(np.std(values, ddof=1) / np.sqrt(values.size))


def main():
    args = parse_args()
    protocol = json.loads((args.run_dir / "protocol.json").read_text())
    result = json.loads((args.run_dir / "result.json").read_text())
    if protocol["arm"] != args.arm or result["arm"] != args.arm:
        raise RuntimeError("arm identity mismatch")
    if protocol["chunking"] or protocol["fallback"]:
        raise RuntimeError("chunking or fallback is enabled")
    gpu_metadata = configure_gpu()

    random.seed(SEED)
    np.random.seed(SEED)
    keras.utils.set_random_seed(SEED)
    kan_model = build_model(KAN_ARM, LATTICE_SIZE, SEED)
    keras.utils.set_random_seed(SEED)
    mlp_model = build_model(MLP_ARM, LATTICE_SIZE, SEED)
    pair_shared_initialization(mlp_model, kan_model)
    model = kan_model if args.arm == KAN_ARM else mlp_model
    if model.parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError("parameter count changed before restore")
    status = tf.train.Checkpoint(model=model).restore(result["checkpoint"])
    status.expect_partial()
    evaluation_dir = args.run_dir / "evaluation"
    evaluation_dir.mkdir(exist_ok=False)

    keras.utils.set_random_seed(EVALUATION_SEED)
    hamiltonian = BarePeriodicHeisenbergHamiltonian(LATTICE_SIZE)
    checker = tf.constant(
        np.asarray(
            [
                1.0 if (x + y) % 2 == 0 else -1.0
                for x in range(LATTICE_SIZE)
                for y in range(LATTICE_SIZE)
            ],
            np.float32,
        )
    )
    neel_zero = np.asarray(
        [
            (x + y) % 2
            for x in range(LATTICE_SIZE)
            for y in range(LATTICE_SIZE)
        ],
        np.float32,
    )
    neel_one = 1.0 - neel_zero

    started = time.perf_counter()
    samples = model.sample(EVALUATION_SAMPLES)
    log_probabilities, log_amplitudes = model.log_probsamps(samples)
    diagonal, off_diagonal, total, opposite, ratios = hamiltonian.components(
        model,
        samples,
        log_amplitudes,
    )
    logits = conditional_logits(model, samples)
    probabilities = tf.nn.softmax(logits, axis=2)
    log_conditionals = tf.nn.log_softmax(logits, axis=2)
    conditional_entropy = -tf.reduce_sum(
        probabilities * log_conditionals,
        axis=2,
    )
    conditional_max = tf.reduce_max(probabilities, axis=2)
    spins = 2.0 * samples - 1.0
    staggered = tf.abs(
        tf.reduce_mean(spins * checker[tf.newaxis, :], axis=1)
    )
    absolute_magnetization = tf.abs(tf.reduce_mean(spins, axis=1))
    opposite_ratios = tf.boolean_mask(ratios, opposite)

    samples_np = samples.numpy()
    logp_np = log_probabilities.numpy()
    diagonal_np = diagonal.numpy()
    off_diagonal_np = off_diagonal.numpy()
    total_np = total.numpy()
    ratio_magnitude_np = tf.abs(opposite_ratios).numpy()
    ratio_phase_cosine_np = tf.cos(tf.math.angle(opposite_ratios)).numpy()
    conditional_entropy_np = conditional_entropy.numpy()
    conditional_max_np = conditional_max.numpy()
    staggered_np = staggered.numpy()
    absolute_magnetization_np = absolute_magnetization.numpy()
    if samples_np.shape != (EVALUATION_SAMPLES, LATTICE_SIZE**2):
        raise RuntimeError(f"unexpected sample shape {samples_np.shape}")
    if not np.all(np.isfinite(total_np)):
        raise RuntimeError("non-finite fresh local energy")

    unique, counts = np.unique(samples_np, axis=0, return_counts=True)
    empirical_probabilities = counts / EVALUATION_SAMPLES
    exact_neel = np.logical_or(
        np.all(samples_np == neel_zero, axis=1),
        np.all(samples_np == neel_one, axis=1),
    )
    hamming_zero = np.sum(samples_np != neel_zero, axis=1)
    hamming_one = np.sum(samples_np != neel_one, axis=1)
    diagonal_per_site = diagonal_np / (LATTICE_SIZE**2)
    off_diagonal_per_site = np.real(off_diagonal_np) / (LATTICE_SIZE**2)
    total_per_site = np.real(total_np) / (LATTICE_SIZE**2)
    summary = {
        "arm": args.arm,
        "branch_kind": protocol["branch_kind"],
        "evaluation_seed": EVALUATION_SEED,
        "evaluation_samples": EVALUATION_SAMPLES,
        "evaluation_batching": "single full 2000-sample by 200-bond call",
        "total_energy_per_site_mean": float(np.mean(total_per_site)),
        "total_energy_per_site_mc_se": sample_mean_se(total_per_site),
        "total_energy_per_site_variance": float(np.var(total_per_site, ddof=1)),
        "total_energy_per_site_imaginary_mean": float(
            np.mean(np.imag(total_np)) / (LATTICE_SIZE**2)
        ),
        "diagonal_energy_per_site_mean": float(np.mean(diagonal_per_site)),
        "diagonal_energy_per_site_mc_se": sample_mean_se(diagonal_per_site),
        "off_diagonal_energy_per_site_mean": float(
            np.mean(off_diagonal_per_site)
        ),
        "off_diagonal_energy_per_site_mc_se": sample_mean_se(
            off_diagonal_per_site
        ),
        "off_diagonal_energy_per_site_imaginary_mean": float(
            np.mean(np.imag(off_diagonal_np)) / (LATTICE_SIZE**2)
        ),
        "unique_configuration_count": int(len(unique)),
        "unique_fraction": float(len(unique) / EVALUATION_SAMPLES),
        "largest_configuration_fraction": float(np.max(counts) / EVALUATION_SAMPLES),
        "collision_effective_support": float(
            1.0 / np.sum(empirical_probabilities**2)
        ),
        "collision_effective_support_fraction": float(
            (1.0 / np.sum(empirical_probabilities**2)) / EVALUATION_SAMPLES
        ),
        "exact_neel_fraction": float(np.mean(exact_neel)),
        "mean_hamming_distance_to_nearest_neel": float(
            np.mean(np.minimum(hamming_zero, hamming_one))
        ),
        "mean_absolute_staggered_magnetization": float(np.mean(staggered_np)),
        "mean_absolute_magnetization": float(
            np.mean(absolute_magnetization_np)
        ),
        "entropy_proxy_nats": float(-np.mean(logp_np)),
        "mean_conditional_entropy_nats": float(
            np.mean(conditional_entropy_np)
        ),
        "mean_max_conditional_probability": float(
            np.mean(conditional_max_np)
        ),
        "fraction_conditionals_above_099": float(
            np.mean(conditional_max_np > 0.99)
        ),
        "fraction_conditionals_above_0999": float(
            np.mean(conditional_max_np > 0.999)
        ),
        "mean_connected_ratio_magnitude": float(
            np.mean(ratio_magnitude_np)
        ),
        "median_connected_ratio_magnitude": float(
            np.median(ratio_magnitude_np)
        ),
        "mean_connected_phase_cosine": float(
            np.mean(ratio_phase_cosine_np)
        ),
        "evaluation_seconds": float(time.perf_counter() - started),
        **gpu_metadata,
    }
    np.save(evaluation_dir / "samples.npy", samples_np)
    np.savez(
        evaluation_dir / "local-energy-components.npz",
        diagonal=diagonal_np,
        off_diagonal=off_diagonal_np,
        total=total_np,
    )
    np.savez(
        evaluation_dir / "conditional-diagnostics.npz",
        entropy=conditional_entropy_np,
        maximum_probability=conditional_max_np,
    )
    (evaluation_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    result["evaluation_pending"] = False
    result["evaluation_summary"] = str(evaluation_dir / "summary.json")
    result["evaluation_seconds"] = summary["evaluation_seconds"]
    (args.run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"EVAL_DONE arm={args.arm} E/site={summary['total_energy_per_site_mean']:.8f} "
        f"Ediag/site={summary['diagonal_energy_per_site_mean']:.8f} "
        f"Eoff/site={summary['off_diagonal_energy_per_site_mean']:.8f} "
        f"mc_se={summary['total_energy_per_site_mc_se']:.8f} "
        f"exact_neel={summary['exact_neel_fraction']:.4f} "
        f"unique={summary['unique_fraction']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
