"""Current winner with a separate vertical-hidden map per KAN branch."""

import random
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
WINNER_SOURCE = (
    PROJECT.parent
    / "Option05_KANCellWriteResidual_L10_H128_S100_T500_Seed101_NoChunk_20260825"
)
sys.path.insert(0, str(WINNER_SOURCE))
from cell_write_model import (  # noqa: E402
    KANCellWriteResidualCell,
    KANCellWriteResidualNQS,
    OPTION_CONFIGS,
)
sys.path.pop(0)
PARENT_SOURCE = (
    PROJECT.parent
    / "Option05_DirectionalVerticalSpinBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825"
)
sys.path.insert(0, str(PARENT_SOURCE))
from vertical_spin_branch_model import DirectionalVerticalSpinBranchNQS  # noqa: E402
sys.path.pop(0)


class SeparateVerticalHiddenBranchCell(KANCellWriteResidualCell):
    """Keep the tied context map and add an independent vertical correction."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.branch_vertical_spin_kernel = self.add_weight(
            name="branch_vertical_spin_kernel",
            shape=(len(self.branches), 2, self.sub_kan_input_dim),
            initializer="zeros",
        )
        self.branch_vertical_hidden_correction_kernel = self.add_weight(
            name="branch_vertical_hidden_correction_kernel",
            shape=(
                len(self.branches),
                self.units,
                self.sub_kan_input_dim,
            ),
            initializer="zeros",
        )

    def call(
        self,
        inputs,
        states,
        vertical_spin,
        vertical_hidden,
        training=False,
    ):
        previous_hidden = states[0]
        previous_cell = states[1]
        previous_branch_states = states[2:]

        gates = tf.matmul(inputs, self.kernel)
        gates += tf.matmul(previous_hidden, self.recurrent_kernel)
        gates += self.bias
        input_logit, forget_logit, candidate_logit = tf.split(
            gates, 3, axis=1
        )
        input_gate = tf.sigmoid(input_logit)
        forget_gate = tf.sigmoid(forget_logit)

        branch_outputs = []
        new_branch_states = []
        for index, (branch, branch_state) in enumerate(
            zip(self.branches, previous_branch_states)
        ):
            branch_input = tf.matmul(
                inputs, self.sub_tkan_recurrent_kernel_inputs[index]
            )
            branch_input += tf.matmul(
                branch_state, self.sub_tkan_recurrent_kernel_states[index]
            )
            branch_input += tf.matmul(
                previous_hidden,
                self.branch_hidden_context_kernel[index],
            )
            branch_input += tf.matmul(
                vertical_hidden,
                self.branch_vertical_hidden_correction_kernel[index],
            )
            branch_input += tf.matmul(
                vertical_spin,
                self.branch_vertical_spin_kernel[index],
            )
            branch_output = branch(branch_input, training=training)
            output_coefficient, state_coefficient = tf.split(
                self.sub_tkan_kernel[index], 2, axis=0
            )
            new_branch_state = (
                output_coefficient * branch_output
                + state_coefficient * branch_state
            )
            branch_outputs.append(branch_output)
            new_branch_states.append(new_branch_state)

        stacked_outputs = tf.stack(branch_outputs, axis=0)
        batch_major_outputs = tf.transpose(stacked_outputs, perm=(1, 0, 2))
        flattened_outputs = tf.reshape(
            batch_major_outputs,
            (
                tf.shape(inputs)[0],
                len(self.branches) * self.sub_kan_output_dim,
            ),
        )
        kan_logit = (
            tf.matmul(flattened_outputs, self.aggregated_weight)
            + self.aggregated_bias
        )
        output_gate = tf.sigmoid(kan_logit)
        candidate = tf.sigmoid(
            candidate_logit + self.candidate_kan_scale * kan_logit
        )
        cell_state = forget_gate * previous_cell + input_gate * candidate
        cell_state += (
            self.kan_cell_write_scale
            * input_gate
            * tf.tanh(kan_logit)
        )
        hidden = output_gate * tf.tanh(cell_state)
        return hidden, [hidden, cell_state] + new_branch_states


class SeparateVerticalHiddenBranchNQS(KANCellWriteResidualNQS):
    """Keep upper-spin branches and learn independent vertical hidden maps."""

    def __init__(self, lattice_size, units=128, seed=101):
        tf.Module.__init__(self, name="option05_separate_vertical_hidden_branch_map")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)
        self.option_id = 5
        self.option_config = OPTION_CONFIGS[5]
        self.units = units
        self.sub_kan_input_dim = self.option_config["sub_kan_input_dim"]
        self.sub_kan_output_dim = self.option_config["sub_kan_output_dim"]
        self.branch_specs = self.option_config["branch_specs"]
        self.cell = SeparateVerticalHiddenBranchCell(
            units=units,
            branch_specs=self.branch_specs,
            sub_kan_input_dim=self.sub_kan_input_dim,
            sub_kan_output_dim=self.sub_kan_output_dim,
            independent_projection_initializers=self.option_config[
                "independent_projection_initializers"
            ],
            seed=seed,
            name="separate_vertical_hidden_branch_cell",
        )
        self.probability_head = keras.layers.Dense(2, name="probability_head")
        self.phase_head = keras.layers.Dense(2, name="phase_head")
        zero_input = tf.zeros((1, 2), tf.float32)
        zero_vertical_spin = tf.zeros((1, 2), tf.float32)
        self.cell(
            zero_input,
            self._zero_states(1),
            zero_vertical_spin,
            tf.zeros((1, units), tf.float32),
            training=False,
        )
        zero_hidden = tf.zeros((1, units), tf.float32)
        self.probability_head(zero_hidden)
        self.phase_head(zero_hidden)
        self.set_lattice(lattice_size)

    def _zero_spin_frontier(self, batch_size):
        frontier = tf.TensorArray(
            tf.float32,
            size=self.L,
            clear_after_read=False,
            element_shape=tf.TensorShape([None, 2]),
        )
        return frontier.unstack(
            tf.zeros((self.L, batch_size, 2), tf.float32)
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
                vertical_hidden,
                training=False,
            )
            hidden_frontier = hidden_frontier.write(x, hidden)
            spin = tf.reshape(
                tf.random.categorical(self._site_logits(hidden), 1), (-1,)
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
                vertical_hidden,
                training=False,
            )
            hidden_frontier = hidden_frontier.write(x, hidden)
            log_conditionals = tf.nn.log_softmax(self._site_logits(hidden), axis=1)
            phases = self._site_phases(hidden)
            spin = snake_samples[:, index]
            log_probabilities += tf.gather(log_conditionals, spin, batch_dims=1)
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
    return SeparateVerticalHiddenBranchNQS(lattice_size, units, seed)
