"""Upper-spin winner with a zero-delta probability-logit residual."""

import sys
from pathlib import Path

import keras
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
WINNER_SOURCE = (
    PROJECT.parent
    / "Option05_DirectionalVerticalSpinBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825"
)
sys.path.insert(0, str(WINNER_SOURCE))
from vertical_spin_branch_model import DirectionalVerticalSpinBranchNQS  # noqa: E402
sys.path.pop(0)


class UpperSpinProbabilityResidualNQS(DirectionalVerticalSpinBranchNQS):
    """Add only a separate causal upper-spin residual to probability logits."""

    def __init__(self, lattice_size, units=128, seed=101):
        super().__init__(lattice_size=lattice_size, units=units, seed=seed)
        self.upper_spin_probability_head = keras.layers.Dense(
            2,
            use_bias=False,
            kernel_initializer="zeros",
            name="upper_spin_probability_residual",
        )
        self.upper_spin_probability_head(tf.zeros((1, 2), tf.float32))

    @property
    def trainable_variables(self):
        return list(super().trainable_variables) + list(
            self.upper_spin_probability_head.trainable_variables
        )

    def _contextual_logits(self, hidden, vertical_spin):
        return self._site_logits(hidden) + self.upper_spin_probability_head(
            vertical_spin
        )

    def sample(self, num_samples):
        previous_spin = tf.zeros((num_samples, 2), tf.float32)
        states = self._zero_states(num_samples)
        hidden_frontier = self._zero_vertical_frontier(num_samples)
        spin_frontier = self._zero_spin_frontier(num_samples)
        sampled = tf.TensorArray(tf.float32, size=self.num_spins)

        def body(index, previous_spin, states, hidden_frontier, spin_frontier, sampled):
            x = self._physical_x(index)
            vertical_hidden = hidden_frontier.read(x)
            vertical_spin = spin_frontier.read(x)
            hidden, new_states = self.cell(
                previous_spin,
                [states[0] + vertical_hidden, *states[1:]],
                vertical_spin,
                training=False,
            )
            hidden_frontier = hidden_frontier.write(x, hidden)
            spin = tf.reshape(
                tf.random.categorical(
                    self._contextual_logits(hidden, vertical_spin), 1
                ),
                (-1,),
            )
            current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            spin_frontier = spin_frontier.write(x, current_spin)
            sampled = sampled.write(index, tf.cast(spin, tf.float32))
            return index + 1, current_spin, new_states, hidden_frontier, spin_frontier, sampled

        _, _, _, _, _, sampled = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (tf.constant(0), previous_spin, states, hidden_frontier, spin_frontier, sampled),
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
        spin_frontier = self._zero_spin_frontier(batch_size)
        log_probabilities = tf.zeros((batch_size,), tf.float32)
        total_phases = tf.zeros((batch_size,), tf.float32)

        def body(
            index,
            previous_spin,
            states,
            hidden_frontier,
            spin_frontier,
            log_probabilities,
            total_phases,
        ):
            x = self._physical_x(index)
            vertical_hidden = hidden_frontier.read(x)
            vertical_spin = spin_frontier.read(x)
            hidden, new_states = self.cell(
                previous_spin,
                [states[0] + vertical_hidden, *states[1:]],
                vertical_spin,
                training=False,
            )
            hidden_frontier = hidden_frontier.write(x, hidden)
            log_conditionals = tf.nn.log_softmax(
                self._contextual_logits(hidden, vertical_spin), axis=1
            )
            phases = self._site_phases(hidden)
            spin = snake_samples[:, index]
            log_probabilities += tf.gather(
                log_conditionals, spin, batch_dims=1
            )
            total_phases += tf.gather(phases, spin, batch_dims=1)
            current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            spin_frontier = spin_frontier.write(x, current_spin)
            return (
                index + 1,
                current_spin,
                new_states,
                hidden_frontier,
                spin_frontier,
                log_probabilities,
                total_phases,
            )

        _, _, _, _, _, log_probabilities, total_phases = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (
                tf.constant(0),
                previous_spin,
                states,
                hidden_frontier,
                spin_frontier,
                log_probabilities,
                total_phases,
            ),
        )
        return log_probabilities, total_phases


def build_model(lattice_size=10, units=128, seed=101):
    return UpperSpinProbabilityResidualNQS(lattice_size, units, seed)
