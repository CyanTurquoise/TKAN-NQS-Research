"""Row-turn winner with a learned causal upper-cell carry strength."""

import sys
from pathlib import Path

import keras
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
WINNER_SOURCE = (
    PROJECT.parent
    / "Option05_RowTurnSpinReset_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
sys.path.insert(0, str(WINNER_SOURCE))
from row_turn_spin_model import RowTurnSpinResetNQS  # noqa: E402
sys.path.pop(0)


class VerticalCellScaleNQS(RowTurnSpinResetNQS):
    """Add a zero-initialized scalar multiplying the same-x upper cell state."""

    def __init__(self, lattice_size, units=128, seed=101):
        super().__init__(lattice_size=lattice_size, units=units, seed=seed)
        self.vertical_cell_scale_holder = keras.layers.Layer(
            name="vertical_cell_scale_holder"
        )
        self.vertical_cell_scale = self.vertical_cell_scale_holder.add_weight(
            name="vertical_cell_scale",
            shape=(),
            initializer="zeros",
            dtype=tf.float32,
        )

    @property
    def trainable_variables(self):
        return list(super().trainable_variables) + [self.vertical_cell_scale]

    def _zero_cell_frontier(self, batch_size):
        frontier = tf.TensorArray(
            tf.float32,
            size=self.L,
            clear_after_read=False,
            element_shape=tf.TensorShape([None, self.units]),
        )
        return frontier.unstack(
            tf.zeros((self.L, batch_size, self.units), tf.float32)
        )

    def sample(self, num_samples):
        previous_spin = tf.zeros((num_samples, 2), tf.float32)
        states = self._zero_states(num_samples)
        hidden_frontier = self._zero_vertical_frontier(num_samples)
        cell_frontier = self._zero_cell_frontier(num_samples)
        spin_frontier = self._zero_spin_frontier(num_samples)
        sampled = tf.TensorArray(tf.float32, size=self.num_spins)

        def body(index, previous_spin, states, hidden_frontier, cell_frontier, spin_frontier, sampled):
            x = self._physical_x(index)
            vertical_hidden = hidden_frontier.read(x)
            vertical_cell = cell_frontier.read(x)
            vertical_spin = spin_frontier.read(x)
            cell_states = [
                states[0] + vertical_hidden,
                states[1] + self.vertical_cell_scale * vertical_cell,
                *states[2:],
            ]
            hidden, new_states = self.cell(
                self._horizontal_spin(index, previous_spin),
                cell_states,
                vertical_spin,
                training=False,
            )
            hidden_frontier = hidden_frontier.write(x, hidden)
            cell_frontier = cell_frontier.write(x, new_states[1])
            spin = tf.reshape(
                tf.random.categorical(self._site_logits(hidden), 1), (-1,)
            )
            current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            spin_frontier = spin_frontier.write(x, current_spin)
            sampled = sampled.write(index, tf.cast(spin, tf.float32))
            return index + 1, current_spin, new_states, hidden_frontier, cell_frontier, spin_frontier, sampled

        _, _, _, _, _, _, sampled = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (tf.constant(0), previous_spin, states, hidden_frontier, cell_frontier, spin_frontier, sampled),
        )
        snake_samples = tf.transpose(sampled.stack(), (1, 0))
        return tf.gather(snake_samples, self.inverse_scan_indices, axis=1)

    def _raw_log_amplitudes(self, samples):
        samples = tf.cast(samples, tf.int32)
        snake_samples = tf.gather(samples, self.scan_indices, axis=1)
        batch_size = tf.shape(samples)[0]
        previous_spin = tf.zeros((batch_size, 2), tf.float32)
        states = self._zero_states(batch_size)
        hidden_frontier = self._zero_vertical_frontier(batch_size)
        cell_frontier = self._zero_cell_frontier(batch_size)
        spin_frontier = self._zero_spin_frontier(batch_size)
        log_probabilities = tf.zeros((batch_size,), tf.float32)
        total_phases = tf.zeros((batch_size,), tf.float32)

        def body(index, previous_spin, states, hidden_frontier, cell_frontier, spin_frontier, log_probabilities, total_phases):
            x = self._physical_x(index)
            vertical_hidden = hidden_frontier.read(x)
            vertical_cell = cell_frontier.read(x)
            vertical_spin = spin_frontier.read(x)
            cell_states = [
                states[0] + vertical_hidden,
                states[1] + self.vertical_cell_scale * vertical_cell,
                *states[2:],
            ]
            hidden, new_states = self.cell(
                self._horizontal_spin(index, previous_spin),
                cell_states,
                vertical_spin,
                training=False,
            )
            hidden_frontier = hidden_frontier.write(x, hidden)
            cell_frontier = cell_frontier.write(x, new_states[1])
            log_conditionals = tf.nn.log_softmax(self._site_logits(hidden), axis=1)
            phases = self._site_phases(hidden)
            spin = snake_samples[:, index]
            log_probabilities += tf.gather(log_conditionals, spin, batch_dims=1)
            total_phases += tf.gather(phases, spin, batch_dims=1)
            current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            spin_frontier = spin_frontier.write(x, current_spin)
            return index + 1, current_spin, new_states, hidden_frontier, cell_frontier, spin_frontier, log_probabilities, total_phases

        _, _, _, _, _, _, log_probabilities, total_phases = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (tf.constant(0), previous_spin, states, hidden_frontier, cell_frontier, spin_frontier, log_probabilities, total_phases),
        )
        return log_probabilities, total_phases


def build_model(lattice_size=10, units=128, seed=101):
    return VerticalCellScaleNQS(lattice_size, units, seed)
