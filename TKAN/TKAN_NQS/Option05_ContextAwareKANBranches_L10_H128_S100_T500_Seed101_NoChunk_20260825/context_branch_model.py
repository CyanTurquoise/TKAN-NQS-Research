"""Fixed-vertical Option 5 whose KAN branches also see the mixed hidden state."""

import random
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
SOURCE_MODEL = (
    PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
)
VERTICAL_SOURCE = (
    PROJECT.parent
    / "Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825"
)
sys.path.insert(0, str(SOURCE_MODEL))
from experimental_tkan import ExperimentalTKANCell  # noqa: E402
from model import OPTION_CONFIGS  # noqa: E402
sys.path.pop(0)
sys.path.insert(0, str(VERTICAL_SOURCE))
from vertical_hidden_model import VerticalHiddenSnakeTKANNQS  # noqa: E402
sys.path.pop(0)


class ContextAwareBranchTKANCell(ExperimentalTKANCell):
    """Option-5 cell with one zero-delta main-hidden projection per branch."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.branch_hidden_context_kernel = self.add_weight(
            name="branch_hidden_context_kernel",
            shape=(
                len(self.branches),
                self.units,
                self.sub_kan_input_dim,
            ),
            initializer="zeros",
        )

    def call(self, inputs, states, training=False):
        previous_hidden = states[0]
        previous_cell = states[1]
        previous_branch_states = states[2:]

        gates = tf.matmul(inputs, self.kernel)
        gates += tf.matmul(previous_hidden, self.recurrent_kernel)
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
            branch_input += tf.matmul(
                previous_hidden,
                self.branch_hidden_context_kernel[index],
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
        output_gate = tf.sigmoid(
            tf.matmul(flattened_outputs, self.aggregated_weight)
            + self.aggregated_bias
        )
        cell_state = forget_gate * previous_cell + input_gate * candidate
        hidden = output_gate * tf.tanh(cell_state)
        return hidden, [hidden, cell_state] + new_branch_states


class ContextAwareBranchVerticalHiddenNQS(VerticalHiddenSnakeTKANNQS):
    """Best fixed-vertical traversal with context-aware SineKAN branches."""

    def __init__(self, lattice_size, units=128, seed=101):
        tf.Module.__init__(self, name="option05_context_aware_kan_branches")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)
        self.option_id = 5
        self.option_config = OPTION_CONFIGS[5]
        self.units = units
        self.sub_kan_input_dim = self.option_config["sub_kan_input_dim"]
        self.sub_kan_output_dim = self.option_config["sub_kan_output_dim"]
        self.branch_specs = self.option_config["branch_specs"]
        self.cell = ContextAwareBranchTKANCell(
            units=units,
            branch_specs=self.branch_specs,
            sub_kan_input_dim=self.sub_kan_input_dim,
            sub_kan_output_dim=self.sub_kan_output_dim,
            independent_projection_initializers=self.option_config[
                "independent_projection_initializers"
            ],
            seed=seed,
            name="context_aware_branch_tkan_cell",
        )
        self.probability_head = keras.layers.Dense(2, name="probability_head")
        self.phase_head = keras.layers.Dense(2, name="phase_head")
        zero_input = tf.zeros((1, 2), tf.float32)
        self.cell(zero_input, self._zero_states(1), training=False)
        zero_hidden = tf.zeros((1, units), tf.float32)
        self.probability_head(zero_hidden)
        self.phase_head(zero_hidden)
        self.set_lattice(lattice_size)


def build_model(lattice_size=10, units=128, seed=101):
    return ContextAwareBranchVerticalHiddenNQS(
        lattice_size=lattice_size,
        units=units,
        seed=seed,
    )
