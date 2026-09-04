"""Checkpoint diagnostics for configuration support and connected amplitudes."""

import numpy as np
import tensorflow as tf


def checkpoint_diagnostics(model, hamiltonian, num_samples, seed):
    tf.keras.utils.set_random_seed(seed)
    samples = model.sample(num_samples)
    log_probabilities, log_amplitudes = model.log_probsamps(
        samples,
        symmetrize=False,
        parity=False,
    )
    spins = 2.0 * samples - 1.0
    left = tf.gather(spins, hamiltonian.first, axis=1)
    right = tf.gather(spins, hamiltonian.second, axis=1)
    opposite = tf.not_equal(left, right)
    diagonal = 0.25 * tf.reduce_sum(left * right, axis=1)
    tiled = tf.broadcast_to(
        samples[:, tf.newaxis, :],
        (tf.shape(samples)[0], hamiltonian.num_bonds, hamiltonian.num_spins),
    )
    flipped = tf.math.floormod(
        tiled + hamiltonian.flip_masks[tf.newaxis, :, :],
        2.0,
    )
    flipped = tf.where(opposite[:, :, tf.newaxis], flipped, tiled)
    _, flipped_log_amplitudes = model.log_probsamps(
        tf.reshape(flipped, (-1, hamiltonian.num_spins)),
        symmetrize=False,
        parity=False,
    )
    ratios = tf.exp(
        tf.reshape(flipped_log_amplitudes, (-1, hamiltonian.num_bonds))
        - log_amplitudes[:, tf.newaxis]
    )
    off_diagonal = 0.5 * tf.reduce_sum(
        tf.cast(opposite, tf.complex64) * ratios,
        axis=1,
    )
    energies = tf.complex(diagonal, tf.zeros_like(diagonal)) + off_diagonal
    opposite_ratios = tf.boolean_mask(ratios, opposite)
    phases = tf.math.angle(opposite_ratios)
    phase_error = tf.atan2(
        tf.sin(phases - np.pi),
        tf.cos(phases - np.pi),
    )
    lattice_size = model.lattice_size
    checker = tf.constant(
        np.asarray(
            [
                1.0 if (x + y) % 2 == 0 else -1.0
                for x in range(lattice_size)
                for y in range(lattice_size)
            ],
            np.float32,
        )
    )
    staggered = tf.abs(
        tf.reduce_mean(spins * checker[tf.newaxis, :], axis=1)
    )
    absolute_magnetization = tf.abs(tf.reduce_mean(spins, axis=1))
    samples_np = samples.numpy()
    unique, counts = np.unique(samples_np, axis=0, return_counts=True)
    neel_zero = np.asarray(
        [
            (x + y) % 2
            for x in range(lattice_size)
            for y in range(lattice_size)
        ],
        np.float32,
    )
    neel_one = 1.0 - neel_zero
    exact_neel = np.logical_or(
        np.all(samples_np == neel_zero, axis=1),
        np.all(samples_np == neel_one, axis=1),
    )
    return {
        "samples": num_samples,
        "seed": seed,
        "unique_configurations": int(len(unique)),
        "largest_configuration_fraction": float(np.max(counts) / num_samples),
        "exact_neel_fraction": float(np.mean(exact_neel)),
        "mean_absolute_staggered_magnetization": float(tf.reduce_mean(staggered)),
        "mean_absolute_magnetization": float(
            tf.reduce_mean(absolute_magnetization)
        ),
        "entropy_proxy_nats": float(-tf.reduce_mean(log_probabilities)),
        "energy_per_site": float(
            tf.reduce_mean(tf.math.real(energies)) / model.num_spins
        ),
        "energy_std_per_site": float(
            tf.math.reduce_std(tf.math.real(energies)) / model.num_spins
        ),
        "diagonal_per_site": float(
            tf.reduce_mean(diagonal) / model.num_spins
        ),
        "offdiagonal_real_per_site": float(
            tf.reduce_mean(tf.math.real(off_diagonal)) / model.num_spins
        ),
        "offdiagonal_imag_per_site": float(
            tf.reduce_mean(tf.math.imag(off_diagonal)) / model.num_spins
        ),
        "opposite_bond_fraction": float(
            tf.reduce_mean(tf.cast(opposite, tf.float32))
        ),
        "mean_ratio_magnitude_opposite": float(
            tf.reduce_mean(tf.abs(opposite_ratios))
        ),
        "median_ratio_magnitude_opposite": float(
            np.median(tf.abs(opposite_ratios).numpy())
        ),
        "mean_cos_flip_phase_opposite": float(tf.reduce_mean(tf.cos(phases))),
        "mean_circular_error_to_pi_radians": float(
            tf.reduce_mean(tf.abs(phase_error))
        ),
        "rms_circular_error_to_pi_radians": float(
            tf.sqrt(tf.reduce_mean(tf.square(phase_error)))
        ),
    }
