"""Option 5 with a rank-4 vertical contribution to the main gate logits."""

import random
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
SOURCE_MODEL = PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
sys.path.insert(0, str(SOURCE_MODEL))
from experimental_tkan import ExperimentalTKANCell  # noqa: E402
from model import OPTION_CONFIGS, SnakeTKANOptionNQS  # noqa: E402
sys.path.pop(0)


VERTICAL_RANK = 4


class LowRankVerticalTKANCell(ExperimentalTKANCell):
    """Option-5 cell with an independent rank-4 vertical hidden gate map."""

    def __init__(self, *args, vertical_rank=VERTICAL_RANK, seed=101, **kwargs):
        super().__init__(*args, seed=seed, **kwargs)
        self.vertical_rank = vertical_rank
        self.vertical_recurrent_left = self.add_weight(
            name="vertical_recurrent_left",
            shape=(self.units, vertical_rank),
            initializer=keras.initializers.Orthogonal(seed=seed + 2000),
        )
        self.vertical_recurrent_right = self.add_weight(
            name="vertical_recurrent_right",
            shape=(vertical_rank, 3 * self.units),
            initializer=keras.initializers.Orthogonal(seed=seed + 2001),
        )

    def call(self, inputs, states, vertical_hidden, training=False):
        previous_hidden = states[0]
        previous_cell = states[1]
        previous_branch_states = states[2:]

        gates = tf.matmul(inputs, self.kernel)
        gates += tf.matmul(previous_hidden, self.recurrent_kernel)
        gates += tf.matmul(
            tf.matmul(vertical_hidden, self.vertical_recurrent_left),
            self.vertical_recurrent_right,
        )
        gates += self.bias
        input_gate, forget_gate, candidate = tf.split(
            tf.sigmoid(gates), 3, axis=1
        )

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
            (tf.shape(inputs)[0], len(self.branches) * self.sub_kan_output_dim),
        )
        output_gate = tf.sigmoid(
            tf.matmul(flattened_outputs, self.aggregated_weight)
            + self.aggregated_bias
        )
        cell_state = forget_gate * previous_cell + input_gate * candidate
        hidden = output_gate * tf.tanh(cell_state)
        return hidden, [hidden, cell_state] + new_branch_states


class LowRankVerticalSnakeTKANNQS(SnakeTKANOptionNQS):
    """Option 5 with a causal rank-4 direction-specific vertical hidden path."""

    def __init__(self, lattice_size, units=128, seed=101):
        tf.Module.__init__(self, name="snake_tkan_option_05_lowrank_vertical")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)
        self.option_id = 5
        self.option_config = OPTION_CONFIGS[5]
        self.units = units
        self.sub_kan_input_dim = self.option_config["sub_kan_input_dim"]
        self.sub_kan_output_dim = self.option_config["sub_kan_output_dim"]
        self.branch_specs = self.option_config["branch_specs"]
        self.cell = LowRankVerticalTKANCell(
            units=units,
            branch_specs=self.branch_specs,
            sub_kan_input_dim=self.sub_kan_input_dim,
            sub_kan_output_dim=self.sub_kan_output_dim,
            independent_projection_initializers=self.option_config[
                "independent_projection_initializers"
            ],
            vertical_rank=VERTICAL_RANK,
            seed=seed,
            name="lowrank_vertical_tkan_cell",
        )
        self.probability_head = keras.layers.Dense(2, name="probability_head")
        self.phase_head = keras.layers.Dense(2, name="phase_head")
        zero_input = tf.zeros((1, 2), tf.float32)
        zero_vertical = tf.zeros((1, units), tf.float32)
        self.cell(
            zero_input,
            self._zero_states(1),
            zero_vertical,
            training=False,
        )
        zero_hidden = tf.zeros((1, units), tf.float32)
        self.probability_head(zero_hidden)
        self.phase_head(zero_hidden)
        self.set_lattice(lattice_size)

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

    def sample(self, num_samples):
        previous_spin = tf.zeros((num_samples, 2), tf.float32)
        states = self._zero_states(num_samples)
        frontier = self._zero_vertical_frontier(num_samples)
        sampled = tf.TensorArray(tf.float32, size=self.num_spins)

        def body(index, previous_spin, states, frontier, sampled):
            x = self._physical_x(index)
            vertical_hidden = frontier.read(x)
            hidden, new_states = self.cell(
                previous_spin, states, vertical_hidden, training=False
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
                previous_spin, states, vertical_hidden, training=False
            )
            frontier = frontier.write(x, hidden)
            log_conditionals = tf.nn.log_softmax(self._site_logits(hidden), axis=1)
            phases = self._site_phases(hidden)
            spin = snake_samples[:, index]
            log_probabilities += tf.gather(log_conditionals, spin, batch_dims=1)
            total_phases += tf.gather(phases, spin, batch_dims=1)
            current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            return index + 1, current_spin, new_states, frontier, log_probabilities, total_phases

        _, _, _, _, log_probabilities, total_phases = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (tf.constant(0), previous_spin, states, frontier, log_probabilities, total_phases),
        )
        return log_probabilities, total_phases


def build_model(lattice_size=10, units=128, seed=101):
    return LowRankVerticalSnakeTKANNQS(lattice_size, units, seed)
