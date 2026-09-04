"""The 0.12x winner plus one causal horizontal-wrap hidden branch path."""

import random
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
PARENT_SOURCE = (
    PROJECT.parent
    / "Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
sys.path.insert(0, str(PARENT_SOURCE))
from vertical_wrap_hidden_model import (  # noqa: E402
    OPTION_CONFIGS,
    VerticalWrapSpinHiddenCell,
    VerticalWrapSpinHiddenNQS,
)
sys.path.pop(0)


PROBABILITY_KERNEL_SCALE = 0.12


class HorizontalWrapHiddenCell(VerticalWrapSpinHiddenCell):
    """Add one zero-delta row-start hidden strength per SineKAN branch."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.branch_horizontal_wrap_hidden_scale = self.add_weight(
            name="branch_horizontal_wrap_hidden_scale",
            shape=(len(self.branches),),
            initializer="zeros",
        )

    def call(
        self,
        inputs,
        states,
        vertical_spin,
        boundary_spin,
        boundary_hidden,
        horizontal_boundary_hidden,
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
                branch_state,
                self.sub_tkan_recurrent_kernel_states[index],
            )
            branch_input += tf.matmul(
                previous_hidden,
                self.branch_hidden_context_kernel[index],
            )
            branch_input += tf.matmul(
                vertical_spin,
                self.branch_vertical_spin_kernel[index],
            )
            branch_input += tf.matmul(
                boundary_spin,
                self.branch_boundary_spin_kernel[index],
            )
            branch_input += (
                self.branch_vertical_wrap_hidden_scale[index]
                * tf.matmul(
                    boundary_hidden,
                    self.branch_hidden_context_kernel[index],
                )
            )
            branch_input += (
                self.branch_horizontal_wrap_hidden_scale[index]
                * tf.matmul(
                    horizontal_boundary_hidden,
                    self.branch_hidden_context_kernel[index],
                )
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
            self.kan_cell_write_scale
            * input_gate
            * tf.tanh(kan_logit)
        )
        hidden = output_gate * tf.tanh(cell_state)
        return hidden, [hidden, cell_state] + new_branch_states


class HorizontalWrapHiddenNQS(VerticalWrapSpinHiddenNQS):
    """Cache each row's first hidden and expose it only at row closure."""

    def __init__(self, lattice_size, units=128, seed=101):
        tf.Module.__init__(self, name="option05_horizontal_wrap_hidden")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)
        self.option_id = 5
        self.option_config = OPTION_CONFIGS[5]
        self.units = units
        self.sub_kan_input_dim = self.option_config["sub_kan_input_dim"]
        self.sub_kan_output_dim = self.option_config["sub_kan_output_dim"]
        self.branch_specs = self.option_config["branch_specs"]
        self.cell = HorizontalWrapHiddenCell(
            units=units,
            branch_specs=self.branch_specs,
            sub_kan_input_dim=self.sub_kan_input_dim,
            sub_kan_output_dim=self.sub_kan_output_dim,
            independent_projection_initializers=self.option_config[
                "independent_projection_initializers"
            ],
            seed=seed,
            name="horizontal_wrap_hidden_cell",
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
            zero_hidden,
            training=False,
        )
        self.probability_head(zero_hidden)
        self.phase_head(zero_hidden)
        self.set_lattice(lattice_size)
        self.probability_head.kernel.assign(
            PROBABILITY_KERNEL_SCALE * self.probability_head.kernel
        )

    def _horizontal_boundary_value(self, index, value):
        return tf.where(
            tf.equal(
                tf.math.floormod(index, self.L),
                self.L - 1,
            ),
            value,
            tf.zeros_like(value),
        )

    def _updated_row_start_hidden(
        self,
        index,
        hidden,
        row_start_hidden,
    ):
        return tf.where(
            tf.equal(tf.math.floormod(index, self.L), 0),
            hidden,
            row_start_hidden,
        )

    def sample(self, num_samples):
        previous_spin = tf.zeros((num_samples, 2), tf.float32)
        states = self._zero_states(num_samples)
        hidden_frontier = self._zero_vertical_frontier(num_samples)
        spin_frontier = self._zero_spin_frontier(num_samples)
        first_spin_frontier = self._zero_first_row_spin_frontier(
            num_samples
        )
        first_hidden_frontier = self._zero_first_row_hidden_frontier(
            num_samples
        )
        row_start_hidden = tf.zeros(
            (num_samples, self.units), tf.float32
        )
        sampled = tf.TensorArray(tf.float32, size=self.num_spins)

        def body(
            index,
            previous_spin,
            states,
            hidden_frontier,
            spin_frontier,
            first_spin_frontier,
            first_hidden_frontier,
            row_start_hidden,
            sampled,
        ):
            x = self._physical_x(index)
            row = tf.math.floordiv(index, self.L)
            vertical_hidden = hidden_frontier.read(x)
            vertical_spin = spin_frontier.read(x)
            first_spin = first_spin_frontier.read(x)
            first_hidden = first_hidden_frontier.read(x)
            horizontal_boundary_hidden = self._horizontal_boundary_value(
                index, row_start_hidden
            )
            hidden, new_states = self.cell(
                self._horizontal_spin(index, previous_spin),
                [states[0] + vertical_hidden, *states[1:]],
                vertical_spin,
                self._vertical_boundary_value(row, first_spin),
                self._vertical_boundary_value(row, first_hidden),
                horizontal_boundary_hidden,
                training=False,
            )
            hidden_frontier = hidden_frontier.write(x, hidden)
            row_start_hidden = self._updated_row_start_hidden(
                index, hidden, row_start_hidden
            )
            spin = tf.reshape(
                tf.random.categorical(self._site_logits(hidden), 1),
                (-1,),
            )
            current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            first_spin_frontier = first_spin_frontier.write(
                x,
                tf.where(tf.equal(row, 0), current_spin, first_spin),
            )
            first_hidden_frontier = first_hidden_frontier.write(
                x,
                tf.where(tf.equal(row, 0), hidden, first_hidden),
            )
            spin_frontier = spin_frontier.write(x, current_spin)
            sampled = sampled.write(index, tf.cast(spin, tf.float32))
            return (
                index + 1,
                current_spin,
                new_states,
                hidden_frontier,
                spin_frontier,
                first_spin_frontier,
                first_hidden_frontier,
                row_start_hidden,
                sampled,
            )

        _, _, _, _, _, _, _, _, sampled = tf.while_loop(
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
                row_start_hidden,
                sampled,
            ),
        )
        return tf.gather(
            tf.transpose(sampled.stack(), (1, 0)),
            self.inverse_scan_indices,
            axis=1,
        )

    def _raw_log_amplitudes(self, samples):
        samples = tf.cast(samples, tf.int32)
        snake_samples = tf.gather(samples, self.scan_indices, axis=1)
        batch_size = tf.shape(samples)[0]
        previous_spin = tf.zeros((batch_size, 2), tf.float32)
        states = self._zero_states(batch_size)
        hidden_frontier = self._zero_vertical_frontier(batch_size)
        spin_frontier = self._zero_spin_frontier(batch_size)
        first_spin_frontier = self._zero_first_row_spin_frontier(
            batch_size
        )
        first_hidden_frontier = self._zero_first_row_hidden_frontier(
            batch_size
        )
        row_start_hidden = tf.zeros(
            (batch_size, self.units), tf.float32
        )
        logp = tf.zeros((batch_size,), tf.float32)
        phase = tf.zeros((batch_size,), tf.float32)

        def body(
            index,
            previous_spin,
            states,
            hidden_frontier,
            spin_frontier,
            first_spin_frontier,
            first_hidden_frontier,
            row_start_hidden,
            logp,
            phase,
        ):
            x = self._physical_x(index)
            row = tf.math.floordiv(index, self.L)
            vertical_hidden = hidden_frontier.read(x)
            vertical_spin = spin_frontier.read(x)
            first_spin = first_spin_frontier.read(x)
            first_hidden = first_hidden_frontier.read(x)
            horizontal_boundary_hidden = self._horizontal_boundary_value(
                index, row_start_hidden
            )
            hidden, new_states = self.cell(
                self._horizontal_spin(index, previous_spin),
                [states[0] + vertical_hidden, *states[1:]],
                vertical_spin,
                self._vertical_boundary_value(row, first_spin),
                self._vertical_boundary_value(row, first_hidden),
                horizontal_boundary_hidden,
                training=False,
            )
            hidden_frontier = hidden_frontier.write(x, hidden)
            row_start_hidden = self._updated_row_start_hidden(
                index, hidden, row_start_hidden
            )
            spin = snake_samples[:, index]
            logp += tf.gather(
                tf.nn.log_softmax(self._site_logits(hidden), axis=1),
                spin,
                batch_dims=1,
            )
            phase += tf.gather(
                self._site_phases(hidden),
                spin,
                batch_dims=1,
            )
            current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            first_spin_frontier = first_spin_frontier.write(
                x,
                tf.where(tf.equal(row, 0), current_spin, first_spin),
            )
            first_hidden_frontier = first_hidden_frontier.write(
                x,
                tf.where(tf.equal(row, 0), hidden, first_hidden),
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
                row_start_hidden,
                logp,
                phase,
            )

        _, _, _, _, _, _, _, _, logp, phase = tf.while_loop(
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
                row_start_hidden,
                logp,
                phase,
            ),
        )
        return logp, phase


def build_model(lattice_size=10, units=128, seed=101):
    return HorizontalWrapHiddenNQS(lattice_size, units, seed)
