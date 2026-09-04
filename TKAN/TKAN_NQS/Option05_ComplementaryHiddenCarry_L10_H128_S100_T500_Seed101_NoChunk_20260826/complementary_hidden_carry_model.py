"""Add a zero-initialized `(1-output_gate)` causal hidden carry."""

import random
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
VERTICAL_WRAP_SOURCE = (
    PROJECT.parent
    / "Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
PARENT_SOURCE = (
    PROJECT.parent
    / "Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
sys.path.insert(0, str(VERTICAL_WRAP_SOURCE))
from vertical_wrap_hidden_model import (  # noqa: E402
    OPTION_CONFIGS,
    VerticalWrapSpinHiddenCell,
    VerticalWrapSpinHiddenNQS,
)
sys.path.pop(0)
sys.path.insert(0, str(PARENT_SOURCE))
from forget_bias_model import HalfForgetBiasInitNQS  # noqa: E402
sys.path.pop(0)


PROBABILITY_KERNEL_SCALE = 0.12
FORGET_BIAS_INITIAL_VALUE = 0.5


class ComplementaryHiddenCarryCell(VerticalWrapSpinHiddenCell):
    """Route causal hidden carry through the complement of the KAN output gate."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.complementary_hidden_carry_scale = self.add_weight(
            name="complementary_hidden_carry_scale",
            shape=(),
            initializer="zeros",
        )

    def call_with_hidden_components(
        self,
        inputs,
        states,
        vertical_spin,
        boundary_spin,
        boundary_hidden,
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
                previous_hidden, self.branch_hidden_context_kernel[index]
            )
            branch_input += tf.matmul(
                vertical_spin, self.branch_vertical_spin_kernel[index]
            )
            branch_input += tf.matmul(
                boundary_spin, self.branch_boundary_spin_kernel[index]
            )
            branch_input += self.branch_vertical_wrap_hidden_scale[
                index
            ] * tf.matmul(
                boundary_hidden, self.branch_hidden_context_kernel[index]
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

        flattened_outputs = tf.reshape(
            tf.transpose(tf.stack(branch_outputs, axis=0), perm=(1, 0, 2)),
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
            self.kan_cell_write_scale * input_gate * tf.tanh(kan_logit)
        )
        main_hidden = output_gate * tf.tanh(cell_state)
        carry_hidden = (
            self.complementary_hidden_carry_scale
            * (1.0 - output_gate)
            * previous_hidden
        )
        hidden = main_hidden + carry_hidden
        return (
            hidden,
            [hidden, cell_state] + new_branch_states,
            main_hidden,
            carry_hidden,
            output_gate,
        )

    def call(
        self,
        inputs,
        states,
        vertical_spin,
        boundary_spin,
        boundary_hidden,
        training=False,
    ):
        hidden, new_states, _, _, _ = self.call_with_hidden_components(
            inputs,
            states,
            vertical_spin,
            boundary_spin,
            boundary_hidden,
            training=training,
        )
        return hidden, new_states


class ComplementaryHiddenCarryNQS(VerticalWrapSpinHiddenNQS):
    """Reconstruct the half-bias parent and append one complementary carry scale."""

    def __init__(self, lattice_size, units=128, seed=101):
        tf.Module.__init__(self, name="option05_complementary_hidden_carry")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)
        self.option_id = 5
        self.option_config = OPTION_CONFIGS[5]
        self.units = units
        self.sub_kan_input_dim = self.option_config["sub_kan_input_dim"]
        self.sub_kan_output_dim = self.option_config["sub_kan_output_dim"]
        self.branch_specs = self.option_config["branch_specs"]
        self.cell = ComplementaryHiddenCarryCell(
            units=units,
            branch_specs=self.branch_specs,
            sub_kan_input_dim=self.sub_kan_input_dim,
            sub_kan_output_dim=self.sub_kan_output_dim,
            independent_projection_initializers=self.option_config[
                "independent_projection_initializers"
            ],
            seed=seed,
            name="vertical_wrap_spin_hidden_cell",
        )
        self.probability_head = keras.layers.Dense(
            2, name="probability_head"
        )
        self.phase_head = keras.layers.Dense(2, name="phase_head")
        zero_spin = tf.zeros((1, 2), tf.float32)
        zero_hidden = tf.zeros((1, units), tf.float32)
        self.cell(
            zero_spin,
            self._zero_states(1),
            zero_spin,
            zero_spin,
            zero_hidden,
            training=False,
        )
        self.probability_head(zero_hidden)
        self.phase_head(zero_hidden)
        self.set_lattice(lattice_size)
        self.probability_head.kernel.assign(
            PROBABILITY_KERNEL_SCALE * self.probability_head.kernel
        )
        bias = self.cell.bias
        bias.assign(
            tf.concat(
                (
                    bias[:units],
                    tf.fill(
                        (units,),
                        tf.cast(FORGET_BIAS_INITIAL_VALUE, bias.dtype),
                    ),
                    bias[2 * units :],
                ),
                axis=0,
            )
        )

    def hidden_carry_statistics(self, samples):
        samples = tf.cast(samples, tf.int32)
        snake_samples = tf.gather(samples, self.scan_indices, axis=1)
        batch_size = tf.shape(samples)[0]
        previous_spin = tf.zeros((batch_size, 2), tf.float32)
        states = self._zero_states(batch_size)
        hidden_frontier = self._zero_vertical_frontier(batch_size)
        spin_frontier = self._zero_spin_frontier(batch_size)
        first_spin_frontier = self._zero_first_row_spin_frontier(batch_size)
        first_hidden_frontier = self._zero_first_row_hidden_frontier(batch_size)
        main_sum_squares = tf.constant(0.0, tf.float32)
        carry_sum_squares = tf.constant(0.0, tf.float32)
        output_gate_sum = tf.constant(0.0, tf.float32)

        def body(
            index,
            previous_spin,
            states,
            hidden_frontier,
            spin_frontier,
            first_spin_frontier,
            first_hidden_frontier,
            main_sum_squares,
            carry_sum_squares,
            output_gate_sum,
        ):
            x = self._physical_x(index)
            row = tf.math.floordiv(index, self.L)
            vertical_hidden = hidden_frontier.read(x)
            vertical_spin = spin_frontier.read(x)
            first_spin = first_spin_frontier.read(x)
            first_hidden = first_hidden_frontier.read(x)
            hidden, new_states, main_hidden, carry_hidden, output_gate = (
                self.cell.call_with_hidden_components(
                    self._horizontal_spin(index, previous_spin),
                    [states[0] + vertical_hidden, *states[1:]],
                    vertical_spin,
                    self._vertical_boundary_value(row, first_spin),
                    self._vertical_boundary_value(row, first_hidden),
                    training=False,
                )
            )
            hidden_frontier = hidden_frontier.write(x, hidden)
            main_sum_squares += tf.reduce_sum(tf.square(main_hidden))
            carry_sum_squares += tf.reduce_sum(tf.square(carry_hidden))
            output_gate_sum += tf.reduce_sum(output_gate)
            spin = snake_samples[:, index]
            current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            first_spin_frontier = first_spin_frontier.write(
                x, tf.where(tf.equal(row, 0), current_spin, first_spin)
            )
            first_hidden_frontier = first_hidden_frontier.write(
                x, tf.where(tf.equal(row, 0), hidden, first_hidden)
            )
            spin_frontier = spin_frontier.write(x, current_spin)
            return (
                index + 1,
                current_spin,
                new_states,
                hidden_frontier,
                spin_frontier,
                first_spin_frontier,
                first_hidden_frontier,
                main_sum_squares,
                carry_sum_squares,
                output_gate_sum,
            )

        *_, main_sum_squares, carry_sum_squares, output_gate_sum = (
            tf.while_loop(
                lambda index, *_: index < self.num_spins,
                body,
                (
                    tf.constant(0),
                    previous_spin,
                    states,
                    hidden_frontier,
                    spin_frontier,
                    first_spin_frontier,
                    first_hidden_frontier,
                    main_sum_squares,
                    carry_sum_squares,
                    output_gate_sum,
                ),
            )
        )
        element_count = tf.cast(
            batch_size * self.num_spins * self.units, tf.float32
        )
        main_rms = tf.sqrt(main_sum_squares / element_count)
        carry_rms = tf.sqrt(carry_sum_squares / element_count)
        output_gate_mean = output_gate_sum / element_count
        return main_rms, carry_rms, carry_rms / main_rms, output_gate_mean


def build_model(lattice_size=10, units=128, seed=101):
    return ComplementaryHiddenCarryNQS(lattice_size, units, seed)
