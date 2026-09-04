"""Periodic square Heisenberg and full-plaquette J1-J2 local energies."""

import numpy as np
import tensorflow as tf


def periodic_square_j1_bonds(lattice_size):
    def site(x, y):
        return x * lattice_size + y

    bonds = []
    for x in range(lattice_size):
        for y in range(lattice_size):
            bonds.append((site(x, y), site((x + 1) % lattice_size, y)))
            bonds.append((site(x, y), site(x, (y + 1) % lattice_size)))
    return bonds


def periodic_square_j2_bonds(lattice_size):
    def site(x, y):
        return x * lattice_size + y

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


class HeisenbergHamiltonian:
    """J1=1 nearest-neighbour square-lattice Hamiltonian."""

    def __init__(self, lattice_size, bond_chunk=32):
        self.lattice_size = lattice_size
        self.num_spins = lattice_size * lattice_size
        self.bonds = periodic_square_j1_bonds(lattice_size)
        self.bond_chunk = bond_chunk
        self._build_tensors(np.ones(len(self.bonds), np.float32))

    def _build_tensors(self, weights):
        first = np.asarray([bond[0] for bond in self.bonds], np.int32)
        second = np.asarray([bond[1] for bond in self.bonds], np.int32)
        masks = np.zeros((len(self.bonds), self.num_spins), np.float32)
        masks[np.arange(len(self.bonds)), first] = 1.0
        masks[np.arange(len(self.bonds)), second] = 1.0
        self.first = tf.constant(first)
        self.second = tf.constant(second)
        self.flip_masks = tf.constant(masks)
        self.weights = tf.constant(weights)

    def __call__(self, model, samples, original_log_amplitudes):
        spins = 2.0 * samples - 1.0
        left = tf.gather(spins, self.first, axis=1)
        right = tf.gather(spins, self.second, axis=1)
        diagonal = 0.25 * tf.reduce_sum(self.weights * left * right, axis=1)
        off_diagonal = tf.zeros_like(original_log_amplitudes)

        for start in range(0, len(self.bonds), self.bond_chunk):
            stop = min(start + self.bond_chunk, len(self.bonds))
            masks = self.flip_masks[start:stop]
            opposite = tf.not_equal(left[:, start:stop], right[:, start:stop])
            tiled = tf.broadcast_to(
                samples[:, tf.newaxis, :],
                (tf.shape(samples)[0], stop - start, self.num_spins),
            )
            flipped = tf.math.floormod(tiled + masks[tf.newaxis, :, :], 2.0)
            flipped = tf.where(opposite[:, :, tf.newaxis], flipped, tiled)
            _, flipped_log_amplitudes = model.log_probsamps(
                tf.reshape(flipped, (-1, self.num_spins))
            )
            ratios = tf.exp(
                tf.reshape(flipped_log_amplitudes, (-1, stop - start))
                - original_log_amplitudes[:, tf.newaxis]
            )
            weighted_opposites = self.weights[start:stop] * tf.cast(
                opposite,
                tf.float32,
            )
            off_diagonal += tf.reduce_sum(
                tf.complex(weighted_opposites, tf.zeros_like(weighted_opposites))
                * ratios,
                axis=1,
            )

        return tf.complex(diagonal, tf.zeros_like(diagonal)) + 0.5 * off_diagonal


class J1J2Hamiltonian(HeisenbergHamiltonian):
    """Full-plaquette square J1-J2 Hamiltonian with fixed couplings."""

    def __init__(self, lattice_size, j2=0.5, bond_chunk=32):
        self.lattice_size = lattice_size
        self.num_spins = lattice_size * lattice_size
        self.j1_bonds = periodic_square_j1_bonds(lattice_size)
        self.j2_bonds = periodic_square_j2_bonds(lattice_size)
        self.bonds = self.j1_bonds + self.j2_bonds
        self.bond_chunk = bond_chunk
        self.j2 = j2
        weights = np.concatenate(
            (
                np.ones(len(self.j1_bonds), np.float32),
                np.full(len(self.j2_bonds), j2, np.float32),
            )
        )
        self._build_tensors(weights)
