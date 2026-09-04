"""Parameter-neutral causal-context path ablations for bare Option 5."""

import sys
from pathlib import Path

import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
VERTICAL_SOURCE = (
    PROJECT.parent
    / "Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825"
)
sys.path.insert(0, str(VERTICAL_SOURCE))
from vertical_hidden_model import (  # noqa: E402
    SnakeTKANOptionNQS,
    VerticalHiddenSnakeTKANNQS,
)
sys.path.pop(0)


class _CausalHiddenFrontier:
    """Shared non-trainable previous-row hidden-state frontier."""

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
        flat_site = self.scan_indices[index]
        return tf.math.floordiv(flat_site, self.L)

    def _is_later_row_start(self, index):
        return tf.logical_and(
            index > 0,
            tf.equal(tf.math.floormod(index, self.L), 0),
        )

    def _distinct_vertical_hidden(self, index, vertical_hidden):
        """Exclude row turns where the upper site is already the chain predecessor."""
        use_vertical = tf.logical_and(
            index >= self.L,
            tf.not_equal(tf.math.floormod(index, self.L), 0),
        )
        return tf.where(
            use_vertical,
            vertical_hidden,
            tf.zeros_like(vertical_hidden),
        )


class PhaseOnlyVerticalContextNQS(_CausalHiddenFrontier, SnakeTKANOptionNQS):
    """Parent recurrence and probabilities; vertical context enters only phase."""

    def __init__(self, lattice_size, units=128, seed=101):
        super().__init__(
            lattice_size=lattice_size,
            option_id="option_05_wide_sine",
            units=units,
            seed=seed,
        )

    def _raw_log_amplitudes(self, samples):
        samples = tf.cast(samples, tf.int32)
        snake_samples = tf.gather(samples, self.scan_indices, axis=1)
        batch_size = tf.shape(samples)[0]
        previous_spin = tf.zeros((batch_size, 2), tf.float32)
        states = self._zero_states(batch_size)
        frontier = self._zero_vertical_frontier(batch_size)
        log_probabilities = tf.zeros((batch_size,), tf.float32)
        total_phases = tf.zeros((batch_size,), tf.float32)

        def body(
            index,
            previous_spin,
            states,
            frontier,
            log_probabilities,
            total_phases,
        ):
            x = self._physical_x(index)
            vertical_hidden = self._distinct_vertical_hidden(
                index, frontier.read(x)
            )
            hidden, new_states = self.cell(
                previous_spin, states, training=False
            )
            frontier = frontier.write(x, hidden)
            log_conditionals = tf.nn.log_softmax(
                self._site_logits(hidden), axis=1
            )
            phases = self._site_phases(hidden + vertical_hidden)
            spin = snake_samples[:, index]
            log_probabilities += tf.gather(
                log_conditionals, spin, batch_dims=1
            )
            total_phases += tf.gather(phases, spin, batch_dims=1)
            previous_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            return (
                index + 1,
                previous_spin,
                new_states,
                frontier,
                log_probabilities,
                total_phases,
            )

        _, _, _, _, log_probabilities, total_phases = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (
                tf.constant(0),
                previous_spin,
                states,
                frontier,
                log_probabilities,
                total_phases,
            ),
        )
        return log_probabilities, total_phases


class ProbabilityOnlyVerticalContextNQS(
    _CausalHiddenFrontier, SnakeTKANOptionNQS
):
    """Parent recurrence and phases; vertical context enters only probabilities."""

    def __init__(self, lattice_size, units=128, seed=101):
        super().__init__(
            lattice_size=lattice_size,
            option_id="option_05_wide_sine",
            units=units,
            seed=seed,
        )

    def sample(self, num_samples):
        previous_spin = tf.zeros((num_samples, 2), tf.float32)
        states = self._zero_states(num_samples)
        frontier = self._zero_vertical_frontier(num_samples)
        sampled = tf.TensorArray(tf.float32, size=self.num_spins)

        def body(index, previous_spin, states, frontier, sampled):
            x = self._physical_x(index)
            vertical_hidden = self._distinct_vertical_hidden(
                index, frontier.read(x)
            )
            hidden, new_states = self.cell(
                previous_spin, states, training=False
            )
            frontier = frontier.write(x, hidden)
            spin = tf.reshape(
                tf.random.categorical(
                    self._site_logits(hidden + vertical_hidden), 1
                ),
                (-1,),
            )
            previous_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            sampled = sampled.write(index, tf.cast(spin, tf.float32))
            return index + 1, previous_spin, new_states, frontier, sampled

        _, _, _, _, sampled = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (
                tf.constant(0),
                previous_spin,
                states,
                frontier,
                sampled,
            ),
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

        def body(
            index,
            previous_spin,
            states,
            frontier,
            log_probabilities,
            total_phases,
        ):
            x = self._physical_x(index)
            vertical_hidden = self._distinct_vertical_hidden(
                index, frontier.read(x)
            )
            hidden, new_states = self.cell(
                previous_spin, states, training=False
            )
            frontier = frontier.write(x, hidden)
            log_conditionals = tf.nn.log_softmax(
                self._site_logits(hidden + vertical_hidden), axis=1
            )
            phases = self._site_phases(hidden)
            spin = snake_samples[:, index]
            log_probabilities += tf.gather(
                log_conditionals, spin, batch_dims=1
            )
            total_phases += tf.gather(phases, spin, batch_dims=1)
            previous_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            return (
                index + 1,
                previous_spin,
                new_states,
                frontier,
                log_probabilities,
                total_phases,
            )

        _, _, _, _, log_probabilities, total_phases = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (
                tf.constant(0),
                previous_spin,
                states,
                frontier,
                log_probabilities,
                total_phases,
            ),
        )
        return log_probabilities, total_phases


class RowTurnCorrectedVerticalHiddenNQS(
    _CausalHiddenFrontier, VerticalHiddenSnakeTKANNQS
):
    """Fixed vertical recurrence without duplicate hidden at snake row turns."""

    def _mixed_recurrent_hidden(self, index, chain_hidden, vertical_hidden):
        return tf.where(
            self._is_later_row_start(index),
            vertical_hidden,
            chain_hidden + vertical_hidden,
        )

    def sample(self, num_samples):
        previous_spin = tf.zeros((num_samples, 2), tf.float32)
        states = self._zero_states(num_samples)
        frontier = self._zero_vertical_frontier(num_samples)
        sampled = tf.TensorArray(tf.float32, size=self.num_spins)

        def body(index, previous_spin, states, frontier, sampled):
            x = self._physical_x(index)
            vertical_hidden = frontier.read(x)
            mixed_hidden = self._mixed_recurrent_hidden(
                index, states[0], vertical_hidden
            )
            hidden, new_states = self.cell(
                previous_spin, [mixed_hidden, *states[1:]], training=False
            )
            frontier = frontier.write(x, hidden)
            spin = tf.reshape(
                tf.random.categorical(self._site_logits(hidden), 1), (-1,)
            )
            previous_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            sampled = sampled.write(index, tf.cast(spin, tf.float32))
            return index + 1, previous_spin, new_states, frontier, sampled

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

        def body(
            index,
            previous_spin,
            states,
            frontier,
            log_probabilities,
            total_phases,
        ):
            x = self._physical_x(index)
            vertical_hidden = frontier.read(x)
            mixed_hidden = self._mixed_recurrent_hidden(
                index, states[0], vertical_hidden
            )
            hidden, new_states = self.cell(
                previous_spin, [mixed_hidden, *states[1:]], training=False
            )
            frontier = frontier.write(x, hidden)
            log_conditionals = tf.nn.log_softmax(
                self._site_logits(hidden), axis=1
            )
            phases = self._site_phases(hidden)
            spin = snake_samples[:, index]
            log_probabilities += tf.gather(
                log_conditionals, spin, batch_dims=1
            )
            total_phases += tf.gather(phases, spin, batch_dims=1)
            previous_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            return (
                index + 1,
                previous_spin,
                new_states,
                frontier,
                log_probabilities,
                total_phases,
            )

        _, _, _, _, log_probabilities, total_phases = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (
                tf.constant(0),
                previous_spin,
                states,
                frontier,
                log_probabilities,
                total_phases,
            ),
        )
        return log_probabilities, total_phases


ARM_MODELS = {
    "phase_only_vertical_context": PhaseOnlyVerticalContextNQS,
    "probability_only_vertical_context": ProbabilityOnlyVerticalContextNQS,
    "row_turn_corrected_vertical_hidden": RowTurnCorrectedVerticalHiddenNQS,
}


def build_model(arm_id, lattice_size=10, units=128, seed=101):
    return ARM_MODELS[arm_id](
        lattice_size=lattice_size,
        units=units,
        seed=seed,
    )
