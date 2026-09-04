"""Scalar-coupled winner with causal previous-row RKAN branch substates."""

import sys
from pathlib import Path

import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
SCALAR_SOURCE = (
    PROJECT.parent
    / "Option05_KANCandidateCoupling_L10_H128_S100_T500_Seed101_NoChunk_20260825"
)
sys.path.insert(0, str(SCALAR_SOURCE))
from kan_candidate_model import KANCandidateCoupledNQS  # noqa: E402
sys.path.pop(0)


class VerticalBranchStateNQS(KANCandidateCoupledNQS):
    """Add only a same-x previous-row frontier for the five branch substates."""

    def _zero_branch_frontier(self, batch_size):
        branch_count = len(self.cell.branches)
        frontier = tf.TensorArray(
            tf.float32,
            size=self.L,
            clear_after_read=False,
            element_shape=tf.TensorShape(
                [None, branch_count, self.sub_kan_output_dim]
            ),
        )
        return frontier.unstack(
            tf.zeros(
                (
                    self.L,
                    batch_size,
                    branch_count,
                    self.sub_kan_output_dim,
                ),
                tf.float32,
            )
        )

    def _merge_causal_states(
        self,
        states,
        vertical_hidden,
        vertical_branch_states,
    ):
        chain_branch_states = tf.stack(states[2:], axis=1)
        mixed_branch_states = chain_branch_states + vertical_branch_states
        return [
            states[0] + vertical_hidden,
            states[1],
            *tf.unstack(mixed_branch_states, axis=1),
        ]

    def sample(self, num_samples):
        previous_spin = tf.zeros((num_samples, 2), tf.float32)
        states = self._zero_states(num_samples)
        hidden_frontier = self._zero_vertical_frontier(num_samples)
        branch_frontier = self._zero_branch_frontier(num_samples)
        sampled = tf.TensorArray(tf.float32, size=self.num_spins)

        def body(
            index,
            previous_spin,
            states,
            hidden_frontier,
            branch_frontier,
            sampled,
        ):
            x = self._physical_x(index)
            cell_states = self._merge_causal_states(
                states,
                hidden_frontier.read(x),
                branch_frontier.read(x),
            )
            hidden, new_states = self.cell(
                previous_spin, cell_states, training=False
            )
            hidden_frontier = hidden_frontier.write(x, hidden)
            branch_frontier = branch_frontier.write(
                x, tf.stack(new_states[2:], axis=1)
            )
            spin = tf.reshape(
                tf.random.categorical(self._site_logits(hidden), 1), (-1,)
            )
            previous_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            sampled = sampled.write(index, tf.cast(spin, tf.float32))
            return (
                index + 1,
                previous_spin,
                new_states,
                hidden_frontier,
                branch_frontier,
                sampled,
            )

        _, _, _, _, _, sampled = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (
                tf.constant(0),
                previous_spin,
                states,
                hidden_frontier,
                branch_frontier,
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
        hidden_frontier = self._zero_vertical_frontier(batch_size)
        branch_frontier = self._zero_branch_frontier(batch_size)
        log_probabilities = tf.zeros((batch_size,), tf.float32)
        total_phases = tf.zeros((batch_size,), tf.float32)

        def body(
            index,
            previous_spin,
            states,
            hidden_frontier,
            branch_frontier,
            log_probabilities,
            total_phases,
        ):
            x = self._physical_x(index)
            cell_states = self._merge_causal_states(
                states,
                hidden_frontier.read(x),
                branch_frontier.read(x),
            )
            hidden, new_states = self.cell(
                previous_spin, cell_states, training=False
            )
            hidden_frontier = hidden_frontier.write(x, hidden)
            branch_frontier = branch_frontier.write(
                x, tf.stack(new_states[2:], axis=1)
            )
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
                hidden_frontier,
                branch_frontier,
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
                branch_frontier,
                log_probabilities,
                total_phases,
            ),
        )
        return log_probabilities, total_phases


def build_model(lattice_size=10, units=128, seed=101):
    return VerticalBranchStateNQS(lattice_size, units, seed)
