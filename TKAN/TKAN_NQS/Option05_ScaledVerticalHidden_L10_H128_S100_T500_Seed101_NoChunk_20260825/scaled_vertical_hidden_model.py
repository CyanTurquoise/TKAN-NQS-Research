"""Option 5 with a learned diagonal scale on the causal vertical hidden path."""

import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
SOURCE_MODEL = PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
sys.path.insert(0, str(SOURCE_MODEL))
from model import SnakeTKANOptionNQS  # noqa: E402
sys.path.pop(0)


class ScaledVerticalHiddenSnakeTKANNQS(SnakeTKANOptionNQS):
    """Option 5 with trainable per-feature vertical-direction strength."""

    def __init__(self, lattice_size, units=128, seed=101):
        super().__init__(
            lattice_size=lattice_size,
            option_id="option_05_wide_sine",
            units=units,
            seed=seed,
        )
        self.vertical_hidden_scale = keras.Variable(
            np.ones((units,), np.float32),
            trainable=True,
            name="vertical_hidden_scale",
        )

    @property
    def trainable_variables(self):
        return super().trainable_variables + [self.vertical_hidden_scale]

    def _zero_vertical_frontier(self, batch_size):
        frontier = tf.TensorArray(
            tf.float32,
            size=self.L,
            clear_after_read=False,
            element_shape=tf.TensorShape([None, self.units]),
        )
        return frontier.unstack(
            tf.zeros((self.L, batch_size, self.units), tf.float32)
        )

    def _physical_x(self, index):
        return tf.math.floordiv(self.scan_indices[index], self.L)

    def _mixed_states(self, states, vertical_hidden):
        return [
            states[0] + self.vertical_hidden_scale * vertical_hidden,
            *states[1:],
        ]

    def sample(self, num_samples):
        previous_spin = tf.zeros((num_samples, 2), tf.float32)
        states = self._zero_states(num_samples)
        frontier = self._zero_vertical_frontier(num_samples)
        sampled = tf.TensorArray(tf.float32, size=self.num_spins)

        def body(index, previous_spin, states, frontier, sampled):
            x = self._physical_x(index)
            vertical_hidden = frontier.read(x)
            hidden, new_states = self.cell(
                previous_spin,
                self._mixed_states(states, vertical_hidden),
                training=False,
            )
            frontier = frontier.write(x, hidden)
            spin = tf.reshape(
                tf.random.categorical(self._site_logits(hidden), 1), (-1,)
            )
            current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            sampled = sampled.write(index, tf.cast(spin, tf.float32))
            return index + 1, current_spin, new_states, frontier, sampled

        _, _, _, _, sampled = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (tf.constant(0), previous_spin, states, frontier, sampled),
        )
        snake_samples = tf.transpose(sampled.stack(), (1, 0))
        return tf.gather(snake_samples, self.inverse_scan_indices, axis=1)

    def _raw_log_amplitudes(self, samples):
        samples = tf.cast(samples, tf.int32)
        snake_samples = tf.gather(samples, self.scan_indices, axis=1)
        batch_size = tf.shape(samples)[0]
        previous_spin = tf.zeros((batch_size, 2), tf.float32)
        states = self._zero_states(batch_size)
        frontier = self._zero_vertical_frontier(batch_size)
        log_probabilities = tf.zeros((batch_size,), tf.float32)
        total_phases = tf.zeros((batch_size,), tf.float32)

        def body(index, previous_spin, states, frontier, log_probabilities, total_phases):
            x = self._physical_x(index)
            vertical_hidden = frontier.read(x)
            hidden, new_states = self.cell(
                previous_spin,
                self._mixed_states(states, vertical_hidden),
                training=False,
            )
            frontier = frontier.write(x, hidden)
            log_conditionals = tf.nn.log_softmax(self._site_logits(hidden), axis=1)
            phases = self._site_phases(hidden)
            spin = snake_samples[:, index]
            log_probabilities += tf.gather(log_conditionals, spin, batch_dims=1)
            total_phases += tf.gather(phases, spin, batch_dims=1)
            current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            return (
                index + 1,
                current_spin,
                new_states,
                frontier,
                log_probabilities,
                total_phases,
            )

        _, _, _, _, log_probabilities, total_phases = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (
                tf.constant(0), previous_spin, states, frontier,
                log_probabilities, total_phases,
            ),
        )
        return log_probabilities, total_phases


def build_model(lattice_size=10, units=128, seed=101):
    return ScaledVerticalHiddenSnakeTKANNQS(
        lattice_size=lattice_size,
        units=units,
        seed=seed,
    )
