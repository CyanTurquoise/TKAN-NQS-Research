"""All-sample, all-bond local energy for the periodic square model."""

import numpy as np
import tensorflow as tf


def periodic_square_bonds(lattice_size):
    def site(x, y):
        return x * lattice_size + y

    bonds = []
    for x in range(lattice_size):
        for y in range(lattice_size):
            bonds.append((site(x, y), site((x + 1) % lattice_size, y)))
            bonds.append((site(x, y), site(x, (y + 1) % lattice_size)))
    return bonds


class HeisenbergHamiltonian:
    """Periodic square J1 Heisenberg Hamiltonian with J2 fixed to zero."""

    def __init__(self, lattice_size, coupling=1.0):
        self.lattice_size = lattice_size
        self.num_spins = lattice_size * lattice_size
        self.coupling = coupling
        self.bonds = periodic_square_bonds(lattice_size)
        self.num_bonds = len(self.bonds)

        first = np.asarray([bond[0] for bond in self.bonds], np.int32)
        second = np.asarray([bond[1] for bond in self.bonds], np.int32)
        masks = np.zeros((self.num_bonds, self.num_spins), np.float32)
        masks[np.arange(self.num_bonds), first] = 1.0
        masks[np.arange(self.num_bonds), second] = 1.0
        self.first = tf.constant(first)
        self.second = tf.constant(second)
        self.flip_masks = tf.constant(masks)

    def __call__(self, model, samples, original_log_amplitudes):
        spins = 2.0 * samples - 1.0
        left = tf.gather(spins, self.first, axis=1)
        right = tf.gather(spins, self.second, axis=1)
        diagonal = 0.25 * self.coupling * tf.reduce_sum(
            left * right,
            axis=1,
        )
        opposite = tf.not_equal(left, right)

        tiled = tf.broadcast_to(
            samples[:, tf.newaxis, :],
            (tf.shape(samples)[0], self.num_bonds, self.num_spins),
        )
        flipped = tf.math.floormod(
            tiled + self.flip_masks[tf.newaxis, :, :],
            2.0,
        )
        flipped = tf.where(opposite[:, :, tf.newaxis], flipped, tiled)
        _, flipped_log_amplitudes = model.log_probsamps(
            tf.reshape(flipped, (-1, self.num_spins))
        )
        ratios = tf.exp(
            tf.reshape(flipped_log_amplitudes, (-1, self.num_bonds))
            - original_log_amplitudes[:, tf.newaxis]
        )
        off_diagonal = 0.5 * self.coupling * tf.reduce_sum(
            tf.cast(opposite, tf.complex64) * ratios,
            axis=1,
        )

        return tf.complex(diagonal, tf.zeros_like(diagonal)) + off_diagonal
