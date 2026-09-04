"""One exact-size, full-batch J1-J2 VMC update for a selected arm and seed."""

import argparse
import os
import sys
import time
from pathlib import Path

if os.environ.get("TF_USE_LEGACY_KERAS") != "1":
    raise RuntimeError("Set TF_USE_LEGACY_KERAS=1 before the production preflight")
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    raise RuntimeError("Set CUDA_VISIBLE_DEVICES to exactly one GPU")

import numpy as np
import tensorflow as tf

from initialization import assign_paired_initialization, snapshot_path
from j1j2_energy import get_J1J2_Energy_Vectorized_square
from protocol import (
    ARMS,
    ARM_CONFIGS,
    HIDDEN_UNITS,
    LATTICE_SIZE,
    LEARNING_RATE,
    SAMPLES,
    SEEDS,
)


PROJECT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    physical = tf.config.list_physical_devices("GPU")
    if len(physical) != 1:
        raise RuntimeError(f"expected exactly one visible GPU, found {physical}")
    tf.config.experimental.set_memory_growth(physical[0], True)
    source = PROJECT / ARM_CONFIGS[args.arm]["source_directory"]
    sys.path.insert(0, str(source))
    from RNN import MDPeriodic, periodic_cMDRNNWavefunction

    model = periodic_cMDRNNWavefunction(
        cell=MDPeriodic,
        systemsize_x=LATTICE_SIZE,
        systemsize_y=LATTICE_SIZE,
        units=HIDDEN_UNITS,
        local_hilbert_space=2,
        seed=args.seed,
        use_complex=True,
        h_symmetries=False,
        kernel_initializer="glorot_uniform",
        tf_dtype=tf.float32,
    )
    build_samples = tf.zeros((2, LATTICE_SIZE**2), tf.float32)
    model.log_probsamps(build_samples, symmetrize=False, parity=False)
    assign_paired_initialization(
        model, args.arm, args.seed, snapshot_path(args.seed)
    )
    tf.random.set_seed(args.seed)
    variables = list(model.rnn.trainable_variables)
    variables += list(model.dense.trainable_variables)
    variables += list(model.dense_phase.trainable_variables)
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
    local_energy = get_J1J2_Energy_Vectorized_square(
        LATTICE_SIZE, model.log_probsamps, j1=1.0, j2=0.5
    )

    @tf.function
    def one_update():
        samples = model.sample(SAMPLES)
        with tf.GradientTape() as tape:
            _, log_amplitudes = model.log_probsamps(
                samples, symmetrize=False, parity=False
            )
            energies = tf.stop_gradient(local_energy(samples, log_amplitudes))
            loss = 2.0 * tf.math.real(
                tf.reduce_mean(tf.math.conj(log_amplitudes) * energies)
                - tf.reduce_mean(tf.math.conj(log_amplitudes))
                * tf.reduce_mean(energies)
            )
        gradients = tape.gradient(loss, variables)
        clipped = [tf.clip_by_value(value, -10.0, 10.0) for value in gradients]
        optimizer.apply_gradients(zip(clipped, variables))
        return loss, tf.reduce_mean(energies), tf.linalg.global_norm(gradients)

    started = time.perf_counter()
    loss, energy, gradient_norm = one_update()
    elapsed = time.perf_counter() - started
    values = np.asarray(
        [
            float(loss.numpy()),
            float(tf.math.real(energy).numpy()),
            float(tf.math.imag(energy).numpy()),
            float(gradient_norm.numpy()),
        ]
    )
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"non-finite production preflight values: {values}")
    parameter_count = sum(int(np.prod(variable.shape)) for variable in variables)
    if parameter_count != ARM_CONFIGS[args.arm]["parameter_count"]:
        raise RuntimeError("production preflight parameter count mismatch")
    print(
        "PRODUCTION_PREFLIGHT_OK "
        f"arm={args.arm} seed={args.seed} samples={SAMPLES} bonds=400 "
        f"connected=40000 chunk_size=None parameters={parameter_count} "
        f"loss={values[0]:.8f} energy_per_site={values[1]/100:.8f} "
        f"gradient_norm={values[3]:.8f} elapsed_seconds={elapsed:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
