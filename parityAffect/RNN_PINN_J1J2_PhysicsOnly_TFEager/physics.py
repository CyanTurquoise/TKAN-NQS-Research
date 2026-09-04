"""Periodic square-lattice J1-J2 local estimators with J1 fixed to one."""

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


class J1J2Hamiltonian:
    """H(g) = H1 + g H2 and its analytic derivative dH/dg = H2."""

    def __init__(self, lattice_size, bond_chunk=32):
        self.lattice_size = lattice_size
        self.num_spins = lattice_size * lattice_size
        self.j1_bonds = periodic_square_j1_bonds(lattice_size)
        self.j2_bonds = periodic_square_j2_bonds(lattice_size)
        self.bonds = self.j1_bonds + self.j2_bonds
        self.bond_chunk = bond_chunk

        first = np.asarray([bond[0] for bond in self.bonds], np.int32)
        second = np.asarray([bond[1] for bond in self.bonds], np.int32)
        masks = np.zeros((len(self.bonds), self.num_spins), np.float32)
        masks[np.arange(len(self.bonds)), first] = 1.0
        masks[np.arange(len(self.bonds)), second] = 1.0
        bond_kind = np.concatenate(
            (
                np.zeros(len(self.j1_bonds), np.float32),
                np.ones(len(self.j2_bonds), np.float32),
            )
        )

        self.first = tf.constant(first)
        self.second = tf.constant(second)
        self.flip_masks = tf.constant(masks)
        self.bond_kind = tf.constant(bond_kind[tf.newaxis, :])

    def _local_energies(
        self,
        model,
        samples,
        couplings,
        original_log_amplitudes,
        j1_scale,
        j2_scale,
    ):
        couplings = tf.reshape(tf.cast(couplings, tf.float32), (-1, 1))
        batch_size = tf.shape(samples)[0]
        j1_scale = tf.broadcast_to(
            tf.reshape(tf.cast(j1_scale, tf.float32), (-1, 1)),
            (batch_size, 1),
        )
        j2_scale = tf.broadcast_to(
            tf.reshape(tf.cast(j2_scale, tf.float32), (-1, 1)),
            (batch_size, 1),
        )
        weights = j1_scale * (1.0 - self.bond_kind) + j2_scale * self.bond_kind

        spins = 2.0 * samples - 1.0
        left = tf.gather(spins, self.first, axis=1)
        right = tf.gather(spins, self.second, axis=1)
        diagonal = 0.25 * tf.reduce_sum(weights * left * right, axis=1)
        off_diagonal = tf.zeros_like(original_log_amplitudes)

        total_bonds = tf.constant(len(self.bonds), tf.int32)
        bond_chunk = tf.constant(self.bond_chunk, tf.int32)

        def condition(start, off_diagonal):
            del off_diagonal
            return start < total_bonds

        def body(start, off_diagonal):
            stop = tf.minimum(start + bond_chunk, total_bonds)
            count = stop - start
            masks = self.flip_masks[start:stop]
            opposite = tf.not_equal(left[:, start:stop], right[:, start:stop])
            tiled = tf.broadcast_to(
                samples[:, tf.newaxis, :],
                tf.stack((batch_size, count, self.num_spins)),
            )
            flipped = tf.math.floormod(tiled + masks[tf.newaxis, :, :], 2.0)
            flipped = tf.where(opposite[:, :, tf.newaxis], flipped, tiled)
            connected_couplings = tf.repeat(couplings, count, axis=0)
            _, flipped_log_amplitudes = model.log_probsamps(
                tf.reshape(flipped, (-1, self.num_spins)),
                connected_couplings,
            )
            ratios = tf.exp(
                tf.reshape(flipped_log_amplitudes, (-1, count))
                - original_log_amplitudes[:, tf.newaxis]
            )
            weighted_opposites = weights[:, start:stop] * tf.cast(
                opposite,
                tf.float32,
            )
            off_diagonal = off_diagonal + tf.reduce_sum(
                tf.complex(
                    weighted_opposites,
                    tf.zeros_like(weighted_opposites),
                )
                * ratios,
                axis=1,
            )
            return stop, off_diagonal

        _, off_diagonal = tf.while_loop(
            condition,
            body,
            (tf.constant(0, tf.int32), off_diagonal),
            parallel_iterations=1,
        )

        return tf.complex(diagonal, tf.zeros_like(diagonal)) + 0.5 * off_diagonal

    def __call__(self, model, samples, couplings, original_log_amplitudes):
        return self._local_energies(
            model,
            samples,
            couplings,
            original_log_amplitudes,
            j1_scale=1.0,
            j2_scale=couplings[:, 0],
        )

    def derivative(self, model, samples, couplings, original_log_amplitudes):
        return self._local_energies(
            model,
            samples,
            couplings,
            original_log_amplitudes,
            j1_scale=0.0,
            j2_scale=1.0,
        )
