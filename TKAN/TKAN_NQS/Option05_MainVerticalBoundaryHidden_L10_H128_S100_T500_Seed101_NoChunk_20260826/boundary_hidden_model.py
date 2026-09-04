"""Route the causal vertical-boundary hidden state into the main recurrence."""

import importlib.util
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
PROBABILITY_PARENT = (
    PROJECT.parent
    / "Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
sys.path.insert(0, str(PARENT_SOURCE))
from vertical_wrap_hidden_model import (  # noqa: E402
    OPTION_CONFIGS,
    VerticalWrapSpinHiddenCell,
    VerticalWrapSpinHiddenNQS,
)
sys.path.pop(0)
PROBABILITY_PARENT_SPEC = importlib.util.spec_from_file_location(
    "main_vertical_boundary_hidden_probability_parent_models",
    PROBABILITY_PARENT / "init_models.py",
)
PROBABILITY_PARENT_MODELS = importlib.util.module_from_spec(
    PROBABILITY_PARENT_SPEC
)
PROBABILITY_PARENT_SPEC.loader.exec_module(PROBABILITY_PARENT_MODELS)
ScaledProbabilityHeadInitNQS = (
    PROBABILITY_PARENT_MODELS.ScaledProbabilityHeadInitNQS
)


class MainVerticalBoundaryHiddenCell(VerticalWrapSpinHiddenCell):
    """Add one zero-delta vertical-boundary path to all packed main gates."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.main_vertical_boundary_hidden_scale = self.add_weight(
            name="main_vertical_boundary_hidden_scale",
            shape=(),
            initializer="zeros",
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
        previous_hidden = states[0]
        previous_cell = states[1]
        previous_branch_states = states[2:]
        main_hidden = (
            previous_hidden
            + self.main_vertical_boundary_hidden_scale * boundary_hidden
        )
        gates = tf.matmul(inputs, self.kernel)
        gates += tf.matmul(main_hidden, self.recurrent_kernel)
        gates += self.bias
        input_logit, forget_logit, candidate_logit = tf.split(gates, 3, axis=1)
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
            branch_input += (
                self.branch_vertical_wrap_hidden_scale[index]
                * tf.matmul(
                    boundary_hidden,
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
            self.kan_cell_write_scale * input_gate * tf.tanh(kan_logit)
        )
        hidden = output_gate * tf.tanh(cell_state)
        return hidden, [hidden, cell_state] + new_branch_states


class MainVerticalBoundaryHiddenNQS(VerticalWrapSpinHiddenNQS):
    """The 0.12-initialized winner plus one main boundary-hidden scalar."""

    def __init__(self, lattice_size, units=128, seed=101):
        tf.Module.__init__(self, name="option05_main_vertical_boundary_hidden")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)
        self.option_id = 5
        self.option_config = OPTION_CONFIGS[5]
        self.units = units
        self.sub_kan_input_dim = self.option_config["sub_kan_input_dim"]
        self.sub_kan_output_dim = self.option_config["sub_kan_output_dim"]
        self.branch_specs = self.option_config["branch_specs"]
        self.cell = MainVerticalBoundaryHiddenCell(
            units=units,
            branch_specs=self.branch_specs,
            sub_kan_input_dim=self.sub_kan_input_dim,
            sub_kan_output_dim=self.sub_kan_output_dim,
            independent_projection_initializers=self.option_config[
                "independent_projection_initializers"
            ],
            seed=seed,
            name="main_vertical_boundary_hidden_cell",
        )
        self.probability_head = keras.layers.Dense(2, name="probability_head")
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
        self.probability_head.kernel.assign(
            0.12 * self.probability_head.kernel
        )
        self.set_lattice(lattice_size)


def build_model(lattice_size=10, units=128, seed=101):
    return MainVerticalBoundaryHiddenNQS(lattice_size, units, seed)
