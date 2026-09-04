"""Full-batch periodic square J1-J2 local energy for the Moss interface."""

import math

import numpy as np
import tensorflow as tf


J1 = 1.0
J2 = 0.5


def periodic_square_j1_bonds(lattice_size):
    def site(x, y):
        return y * lattice_size + x

    bonds = []
    for x in range(lattice_size):
        for y in range(lattice_size):
            bonds.append((site(x, y), site((x + 1) % lattice_size, y)))
            bonds.append((site(x, y), site(x, (y + 1) % lattice_size)))
    return bonds


def periodic_square_j2_bonds(lattice_size):
    def site(x, y):
        return y * lattice_size + x

    bonds = []
    for x in range(lattice_size):
        for y in range(lattice_size):
            bonds.append(
                (site(x, y), site((x + 1) % lattice_size, (y + 1) % lattice_size))
            )
            bonds.append(
                (site(x, y), site((x + 1) % lattice_size, (y - 1) % lattice_size))
            )
    return bonds


def get_J1J2_Energy_Vectorized_square(
    lattice_size,
    log_fxn,
    j1=J1,
    j2=J2,
    symmetrize=False,
    parity=False,
    tf_dtype=tf.float32,
):
    """Return the unchunked local-energy callable for H=J1*H1+J2*H2."""
    j1_bonds = periodic_square_j1_bonds(lattice_size)
    j2_bonds = periodic_square_j2_bonds(lattice_size)
    bonds = j1_bonds + j2_bonds
    first = np.asarray([bond[0] for bond in bonds], np.int32)
    second = np.asarray([bond[1] for bond in bonds], np.int32)
    masks = np.zeros((len(bonds), lattice_size * lattice_size), np.float32)
    masks[np.arange(len(bonds)), first] = 1.0
    masks[np.arange(len(bonds)), second] = 1.0
    weights = np.concatenate(
        (
            np.full(len(j1_bonds), j1, np.float32),
            np.full(len(j2_bonds), j2, np.float32),
        )
    )
    first = tf.constant(first)
    second = tf.constant(second)
    flip_masks = tf.constant(masks, dtype=tf_dtype)
    weights = tf.constant(weights, dtype=tf_dtype)

    def local_energy(samples, original_log_amplitudes):
        spins = 2.0 * samples - 1.0
        left = tf.gather(spins, first, axis=1)
        right = tf.gather(spins, second, axis=1)
        diagonal = 0.25 * tf.reduce_sum(weights[tf.newaxis, :] * left * right, axis=1)
        opposite = tf.not_equal(left, right)
        tiled = tf.broadcast_to(
            samples[:, tf.newaxis, :],
            (tf.shape(samples)[0], len(bonds), lattice_size * lattice_size),
        )
        flipped_values = tf.math.floormod(
            tiled + flip_masks[tf.newaxis, :, :], 2.0
        )
        flipped = tf.where(opposite[:, :, tf.newaxis], flipped_values, tiled)
        _, flipped_log_amplitudes = log_fxn(
            tf.reshape(flipped, (-1, lattice_size * lattice_size)),
            symmetrize=symmetrize,
            parity=parity,
        )
        ratios = tf.exp(
            tf.reshape(flipped_log_amplitudes, (-1, len(bonds)))
            - original_log_amplitudes[:, tf.newaxis]
        )
        active_weights = weights[tf.newaxis, :] * tf.cast(opposite, tf_dtype)
        off_diagonal = 0.5 * tf.reduce_sum(
            tf.complex(active_weights, tf.zeros_like(active_weights)) * ratios,
            axis=1,
        )
        return tf.complex(diagonal, tf.zeros_like(diagonal)) + off_diagonal

    return local_energy


def get_legacy_train_compatible_J1J2_energy(
    j1,
    nearest_neighbour_interactions,
    log_fxn,
    marshall_sign=False,
    symmetrize=False,
    parity=False,
    tf_dtype=tf.float32,
):
    """Match the original train.py energy-factory signature without chunks."""
    if marshall_sign:
        raise ValueError("this J1-J2 experiment locks Marshall sign off")
    interactions = np.asarray(nearest_neighbour_interactions, dtype=np.int32)
    num_spins = int(np.max(interactions)) + 1
    lattice_size = int(round(math.sqrt(num_spins)))
    if lattice_size * lattice_size != num_spins:
        raise ValueError("nearest-neighbour interactions do not describe a square lattice")
    expected_j1 = periodic_square_j1_bonds(lattice_size)
    observed_edges = {tuple(sorted(map(int, bond))) for bond in interactions}
    expected_edges = {tuple(sorted(map(int, bond))) for bond in expected_j1}
    if observed_edges != expected_edges or len(interactions) != len(expected_j1):
        raise ValueError("nearest-neighbour bonds differ from the locked square convention")
    return get_J1J2_Energy_Vectorized_square(
        lattice_size,
        log_fxn,
        j1=j1,
        j2=J2,
        symmetrize=symmetrize,
        parity=parity,
        tf_dtype=tf_dtype,
    )
