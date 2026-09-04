"""Original periodic Moss with only softmax replaced by exact MOD."""

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
MOSS_SQUARE = WORKSPACE / "Moss" / "Square"
sys.path.insert(0, str(MOSS_SQUARE))
from RNN import MDPeriodic, periodic_cMDRNNWavefunction  # noqa: E402
sys.path.pop(0)


class MossExactModulusNQS(periodic_cMDRNNWavefunction):
    """Preserve Moss traversal/state/phase logic and use Eq. (10) conditionals."""

    @staticmethod
    def modulus_probabilities(raw_outputs):
        squared = tf.square(raw_outputs)
        return squared / tf.reduce_sum(squared, axis=-1, keepdims=True)

    def _empty_periodic_context(self, batch_size):
        states = {}
        inputs = {}
        for y in range(-2, self.Ny):
            for x in range(-2, self.Nx + 2):
                states[f"{x}{y}"] = self.rnn.get_initial_state(
                    batch_size=batch_size,
                    dtype=self.tf_dtype,
                )
                inputs[f"{x}{y}"] = tf.zeros(
                    (batch_size, self.local_hilbert_space),
                    dtype=self.tf_dtype,
                )
        return states, inputs

    def _scan_x(self, y):
        if y % 2 == 0:
            return range(self.Nx)
        return range(self.Nx - 1, -1, -1)

    def _neighbours(self, x, y, inputs, states):
        if y % 2 == 0:
            neighbour_inputs = (
                inputs[f"{x - 1}{y}"],
                inputs[f"{x}{y - 1}"],
                inputs[f"{(x + 1) % self.Nx}{y}"],
                inputs[f"{x}{(y + 1) % self.Ny}"],
            )
            neighbour_states = (
                states[f"{x - 1}{y}"],
                states[f"{x}{y - 1}"],
                states[f"{(x + 1) % self.Nx}{y}"],
                states[f"{x}{(y + 1) % self.Ny}"],
            )
        else:
            neighbour_inputs = (
                inputs[f"{x + 1}{y}"],
                inputs[f"{x}{y - 1}"],
                inputs[f"{(x - 1) % self.Nx}{y}"],
                inputs[f"{x}{(y + 1) % self.Ny}"],
            )
            neighbour_states = (
                states[f"{x + 1}{y}"],
                states[f"{x}{y - 1}"],
                states[f"{(x - 1) % self.Nx}{y}"],
                states[f"{x}{(y + 1) % self.Ny}"],
            )
        return neighbour_inputs, neighbour_states

    def sample(self, num_samples):
        samples = [[[] for _ in range(self.Nx)] for _ in range(self.Ny)]
        states, inputs = self._empty_periodic_context(num_samples)
        num_up = tf.zeros(num_samples, dtype=self.tf_dtype)
        num_generated_spins = 0

        for y in range(self.Ny):
            for x in self._scan_x(y):
                neighbour_inputs, neighbour_states = self._neighbours(
                    x, y, inputs, states
                )
                hidden, states[f"{x}{y}"] = self.rnn(
                    neighbour_inputs,
                    neighbour_states,
                )
                probabilities = self.modulus_probabilities(self.dense(hidden))
                if self.h_symmetries:
                    probabilities = self.mag_normalization(
                        probabilities,
                        num_up,
                        num_generated_spins,
                    )
                spin = tf.reshape(
                    tf.random.categorical(tf.math.log(probabilities), 1),
                    (-1,),
                )
                spin_one_hot = tf.one_hot(
                    spin,
                    depth=self.local_hilbert_space,
                    dtype=self.tf_dtype,
                )
                num_generated_spins += 1
                num_up += tf.cast(spin, self.tf_dtype)
                inputs[f"{x}{y}"] = spin_one_hot
                samples[x][y] = tf.expand_dims(spin, axis=-1)

        samples = tf.transpose(tf.stack(samples, axis=0), perm=(2, 0, 1, 3))
        return tf.cast(
            tf.reshape(samples, (-1, self.Nx * self.Ny)),
            self.tf_dtype,
        )

    def log_probsamps(self, samples, symmetrize=False, parity=False):
        num_samples = samples.shape[0]
        samples = tf.cast(samples, tf.int32)
        if symmetrize:
            samples, num_symmetries = self.apply_symmetries(samples, parity)
            samples = tf.reshape(
                samples,
                (num_symmetries * num_samples, self.Ny, self.Nx),
            )
        else:
            samples = tf.reshape(samples, (num_samples, self.Ny, self.Nx))
            num_symmetries = 1

        snake_samples = tf.transpose(samples, perm=(1, 2, 0))
        batch_size = num_symmetries * num_samples
        states, inputs = self._empty_periodic_context(batch_size)
        probabilities_by_site = [
            [[] for _ in range(self.Nx)] for _ in range(self.Ny)
        ]
        phases_by_site = [[[] for _ in range(self.Nx)] for _ in range(self.Ny)]
        num_up = tf.zeros(batch_size, dtype=self.tf_dtype)
        num_generated_spins = 0

        for y in range(self.Ny):
            for x in self._scan_x(y):
                neighbour_inputs, neighbour_states = self._neighbours(
                    x, y, inputs, states
                )
                hidden, states[f"{x}{y}"] = self.rnn(
                    neighbour_inputs,
                    neighbour_states,
                )
                probabilities = self.modulus_probabilities(self.dense(hidden))
                if self.use_complex:
                    phase_values = self.softsign(self.dense_phase(hidden))
                if self.h_symmetries:
                    probabilities = self.mag_normalization(
                        probabilities,
                        num_up,
                        num_generated_spins,
                    )

                spin = snake_samples[x, y]
                inputs[f"{x}{y}"] = tf.cast(
                    tf.one_hot(spin, self.local_hilbert_space, axis=-1),
                    self.tf_dtype,
                )
                num_generated_spins += 1
                num_up += tf.cast(spin, self.tf_dtype)
                probabilities_by_site[x][y] = probabilities
                if self.use_complex:
                    phases_by_site[x][y] = phase_values

        one_hot_samples = tf.transpose(
            tf.one_hot(
                tf.cast(snake_samples, tf.int32),
                depth=self.local_hilbert_space,
                dtype=self.tf_dtype,
            ),
            perm=(2, 0, 1, 3),
        )
        probabilities_by_site = tf.transpose(
            tf.stack(probabilities_by_site, axis=0),
            perm=(2, 0, 1, 3),
        )
        selected_probabilities = tf.reduce_sum(
            probabilities_by_site * one_hot_samples,
            axis=3,
        )
        log_probabilities = tf.reduce_sum(
            tf.reduce_sum(tf.math.log(selected_probabilities), axis=2),
            axis=1,
        )

        if self.use_complex:
            phases_by_site = tf.transpose(
                tf.stack(phases_by_site, axis=0),
                perm=(2, 0, 1, 3),
            )
            total_phases = tf.reduce_sum(
                tf.reduce_sum(
                    tf.reduce_sum(phases_by_site * one_hot_samples, axis=3),
                    axis=2,
                ),
                axis=1,
            )
            total_phases = tf.cast(total_phases, self.tf_dtype)
        else:
            total_phases = tf.zeros_like(log_probabilities)

        log_amplitudes = tf.complex(0.5 * log_probabilities, total_phases)
        if symmetrize:
            log_probabilities, log_amplitudes = self.average_symmetries(
                log_probabilities,
                total_phases,
                num_symmetries,
                num_samples,
            )
        return log_probabilities, log_amplitudes


def build_model(lattice_size=10, units=70, seed=101):
    return MossExactModulusNQS(
        systemsize_x=lattice_size,
        systemsize_y=lattice_size,
        units=units,
        local_hilbert_space=2,
        cell=MDPeriodic,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
        kernel_initializer="glorot_uniform",
        tf_dtype=tf.float32,
    )
