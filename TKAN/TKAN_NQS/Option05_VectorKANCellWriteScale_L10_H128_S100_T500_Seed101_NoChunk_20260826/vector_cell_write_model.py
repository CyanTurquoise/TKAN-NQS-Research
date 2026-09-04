"""Replace the scalar signed KAN cell-write strength with an H-vector."""

import random
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
CONTEXT_SOURCE = (
    PROJECT.parent
    / "Option05_ContextAwareKANBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825"
)
VERTICAL_WRAP_SOURCE = (
    PROJECT.parent
    / "Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
PARENT_SOURCE = (
    PROJECT.parent
    / "Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
sys.path.insert(0, str(CONTEXT_SOURCE))
from context_branch_model import ContextAwareBranchTKANCell  # noqa: E402
sys.path.pop(0)
sys.path.insert(0, str(VERTICAL_WRAP_SOURCE))
from vertical_wrap_hidden_model import (  # noqa: E402
    OPTION_CONFIGS,
    VerticalWrapSpinHiddenNQS,
)
sys.path.pop(0)
sys.path.insert(0, str(PARENT_SOURCE))
from forget_bias_model import HalfForgetBiasInitNQS  # noqa: E402
sys.path.pop(0)


PROBABILITY_KERNEL_SCALE = 0.12
FORGET_BIAS_INITIAL_VALUE = 0.5


class VectorKANCellWriteScaleCell(ContextAwareBranchTKANCell):
    """Current periodic cell with beta replaced by one value per H channel."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.candidate_kan_scale = self.add_weight(
            name="candidate_kan_scale", shape=(), initializer="zeros"
        )
        self.kan_cell_write_scale = self.add_weight(
            name="kan_cell_write_scale",
            shape=(self.units,),
            initializer="zeros",
        )
        self.branch_vertical_spin_kernel = self.add_weight(
            name="branch_vertical_spin_kernel",
            shape=(len(self.branches), 2, self.sub_kan_input_dim),
            initializer="zeros",
        )
        self.branch_boundary_spin_kernel = self.add_weight(
            name="branch_boundary_spin_kernel",
            shape=(len(self.branches), 2, self.sub_kan_input_dim),
            initializer="zeros",
        )
        self.branch_vertical_wrap_hidden_scale = self.add_weight(
            name="branch_vertical_wrap_hidden_scale",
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
            self.kan_cell_write_scale
            * input_gate
            * tf.tanh(kan_logit)
        )
        hidden = output_gate * tf.tanh(cell_state)
        return hidden, [hidden, cell_state] + new_branch_states


class VectorKANCellWriteScaleNQS(VerticalWrapSpinHiddenNQS):
    """Reconstruct the half-bias winner with only vector beta substituted."""

    def __init__(self, lattice_size, units=128, seed=101):
        tf.Module.__init__(self, name="option05_vector_kan_cell_write_scale")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)
        self.option_id = 5
        self.option_config = OPTION_CONFIGS[5]
        self.units = units
        self.sub_kan_input_dim = self.option_config["sub_kan_input_dim"]
        self.sub_kan_output_dim = self.option_config["sub_kan_output_dim"]
        self.branch_specs = self.option_config["branch_specs"]
        self.cell = VectorKANCellWriteScaleCell(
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
        self.cell(
            zero_spin,
            self._zero_states(1),
            zero_spin,
            zero_spin,
            tf.zeros((1, units), tf.float32),
            training=False,
        )
        zero_hidden = tf.zeros((1, units), tf.float32)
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


def build_model(lattice_size=10, units=128, seed=101):
    return VectorKANCellWriteScaleNQS(lattice_size, units, seed)
