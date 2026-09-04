"""Unconstrained control for the five-branch LayerNorm EKAN TKAN-NQS.

This is a copy-on-write sibling of the live ``z2_5branch_layernorm`` arm.  It
keeps the raw tensor shapes, seeded initializers, fixed grids, gated cubic
B-spline-plus-SiLU features, recurrent equations, heads, and snake traversal.
The sole architectural factor removed is internal global-spin-flip Z2
enforcement: every raw affine tensor is used directly and LayerNorm affine
vectors are ordinary untied vectors.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


_VERIFIED_EKAN_DIR = (
    Path(__file__).resolve().parents[1]
    / "EKAN_Z2_Option05_NoChunk_L10_H128_S100_T200_Seeds101_103_20260824"
)
sys.path.insert(0, str(_VERIFIED_EKAN_DIR))
try:
    from ekan_tf import EKANLayerTF, EKANLiftTF  # noqa: E402
finally:
    sys.path.pop(0)


BRANCH_COUNT = 5
BRANCH_INPUT_DIM = 4
BRANCH_OUTPUT_DIM = 8
EKAN_GRID_SIZE = 3
EKAN_SPLINE_ORDER = 3
EKAN_GRID_EPSILON = 1.0
LAYERNORM_EPSILON = 1e-3


def _identity_actions(dimension: int) -> np.ndarray:
    """Return the inert singleton action required by the shared EKAN builder."""

    return np.eye(dimension, dtype=np.float32)[None, :, :]


class UnconstrainedEKANLift(EKANLiftTF):
    """The verified EKAN lift with its raw kernel and bias used directly."""

    def projected_kernel(self) -> tf.Tensor:
        return self.raw_kernel

    def projected_bias(self) -> tf.Tensor:
        return self.raw_bias


class UnconstrainedEKANLayer(EKANLayerTF):
    """Verified gated EKAN basis followed by an unconstrained raw affine map."""

    def projected_kernel(self) -> tf.Tensor:
        return tf.reshape(
            self.raw_kernel,
            (self.output_dim, self.basis_count, self.input_dim),
        )

    def projected_bias(self) -> tf.Tensor:
        return self.raw_bias


class OrdinaryLayerNorm(keras.layers.Layer):
    """Last-axis LayerNorm with ordinary, independently trainable affine terms."""

    def __init__(self, epsilon: float = LAYERNORM_EPSILON, **kwargs) -> None:
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def build(self, input_shape) -> None:
        dimension = int(input_shape[-1])
        self.gamma = self.add_weight(
            name="gamma",
            shape=(dimension,),
            initializer="ones",
        )
        self.beta = self.add_weight(
            name="beta",
            shape=(dimension,),
            initializer="zeros",
        )
        super().build(input_shape)

    def call(self, inputs) -> tf.Tensor:
        inputs = tf.cast(inputs, self.compute_dtype)
        mean, variance = tf.nn.moments(inputs, axes=(-1,), keepdims=True)
        normalized = (inputs - mean) * tf.math.rsqrt(variance + self.epsilon)
        return normalized * self.gamma + self.beta


class UnconstrainedLayerNormEKAN(keras.layers.Layer):
    """One raw ``4 -> 8`` gated EKAN branch with ordinary LayerNorm."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        seed: int,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.input_dim = input_dim
        self.output_dim = output_dim
        input_actions = _identity_actions(input_dim)
        output_actions = _identity_actions(output_dim)
        self.lift = UnconstrainedEKANLift(
            input_dim=input_dim,
            output_dim=input_dim,
            input_actions=input_actions,
            output_actions=input_actions,
            seed=seed,
            name="lift",
        )
        self.layer = UnconstrainedEKANLayer(
            input_dim=input_dim,
            output_dim=output_dim,
            input_actions=input_actions,
            output_actions=output_actions,
            grid_size=EKAN_GRID_SIZE,
            spline_order=EKAN_SPLINE_ORDER,
            grid_eps=EKAN_GRID_EPSILON,
            gate_indices=np.arange(input_dim),
            seed=seed + 1,
            name="ekan_layer",
        )
        self.normalization = OrdinaryLayerNorm(name="layer_norm")

    @property
    def grid(self) -> tf.Variable:
        return self.layer.grid

    def build(self, input_shape) -> None:
        self.lift.build(input_shape)
        self.normalization.build((None, self.input_dim))
        self.layer.build((None, self.input_dim))
        super().build(input_shape)

    def call(self, inputs, training: bool = False) -> tf.Tensor:
        del training
        values = self.lift(inputs)
        values = self.normalization(values)
        return self.layer(values)[:, : self.output_dim]


class UnconstrainedDense(keras.layers.Layer):
    """Dense map matching the constrained head shapes and initialization."""

    def __init__(self, units: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape) -> None:
        input_dim = int(input_shape[-1])
        self.kernel = self.add_weight(
            name="kernel",
            shape=(input_dim, self.units),
            initializer="glorot_uniform",
        )
        self.bias = self.add_weight(
            name="bias",
            shape=(self.units,),
            initializer="zeros",
        )
        super().build(input_shape)

    def call(self, inputs) -> tf.Tensor:
        return tf.matmul(inputs, self.kernel) + self.bias


class UnconstrainedLayerNormEKANTKANCell(keras.layers.Layer):
    """The verified TKAN recurrence with every raw tensor used directly."""

    def __init__(self, units: int, seed: int = 101, **kwargs) -> None:
        super().__init__(**kwargs)
        self.units = units
        self.branch_count = BRANCH_COUNT
        self.sub_kan_input_dim = BRANCH_INPUT_DIM
        self.sub_kan_output_dim = BRANCH_OUTPUT_DIM
        self.state_size = [units, units] + [BRANCH_OUTPUT_DIM] * BRANCH_COUNT
        self.output_size = units
        self.branches = []
        for index in range(BRANCH_COUNT):
            branch = UnconstrainedLayerNormEKAN(
                input_dim=BRANCH_INPUT_DIM,
                output_dim=BRANCH_OUTPUT_DIM,
                seed=seed + 100 + index,
                name=f"ekan_branch_{index}",
            )
            self.branches.append(branch)
            setattr(self, f"branch_{index}", branch)

    def build(self, input_shape) -> None:
        input_dim = int(input_shape[-1])
        recurrent_initializer = keras.initializers.get("orthogonal")
        self.kernel = self.add_weight(
            name="kernel",
            shape=(input_dim, 3 * self.units),
            initializer="glorot_uniform",
        )
        self.recurrent_kernel = self.add_weight(
            name="recurrent_kernel",
            shape=(self.units, 3 * self.units),
            initializer=recurrent_initializer,
        )
        gate_bias = np.concatenate(
            (
                np.zeros(self.units, np.float32),
                np.ones(self.units, np.float32),
                np.zeros(self.units, np.float32),
            )
        )
        self.bias = self.add_weight(
            name="bias",
            shape=(3 * self.units,),
            initializer=keras.initializers.Constant(gate_bias),
        )
        self.sub_tkan_kernel = self.add_weight(
            name="sub_tkan_kernel",
            shape=(BRANCH_COUNT, 2 * BRANCH_OUTPUT_DIM),
            initializer=recurrent_initializer,
        )
        self.sub_tkan_recurrent_kernel_inputs = self.add_weight(
            name="sub_tkan_recurrent_kernel_inputs",
            shape=(BRANCH_COUNT, input_dim, BRANCH_INPUT_DIM),
            initializer=recurrent_initializer,
        )
        self.sub_tkan_recurrent_kernel_states = self.add_weight(
            name="sub_tkan_recurrent_kernel_states",
            shape=(BRANCH_COUNT, BRANCH_OUTPUT_DIM, BRANCH_INPUT_DIM),
            initializer=recurrent_initializer,
        )
        self.aggregated_weight = self.add_weight(
            name="aggregated_weight",
            shape=(BRANCH_COUNT * BRANCH_OUTPUT_DIM, self.units),
            initializer="glorot_uniform",
        )
        self.aggregated_bias = self.add_weight(
            name="aggregated_bias",
            shape=(self.units,),
            initializer="zeros",
        )
        for branch in self.branches:
            branch.build((None, BRANCH_INPUT_DIM))
        super().build(input_shape)

    def branch_inputs(self, inputs, branch_states):
        values = []
        for index, branch_state in enumerate(branch_states):
            branch_input = tf.matmul(
                inputs,
                self.sub_tkan_recurrent_kernel_inputs[index],
            )
            branch_input += tf.matmul(
                branch_state,
                self.sub_tkan_recurrent_kernel_states[index],
            )
            values.append(branch_input)
        return values

    def call(self, inputs, states, training: bool = False):
        previous_hidden = states[0]
        previous_cell = states[1]
        previous_branch_states = states[2:]

        gates = tf.matmul(inputs, self.kernel)
        gates += tf.matmul(previous_hidden, self.recurrent_kernel)
        gates += self.bias
        input_gate, forget_gate, candidate = tf.split(
            tf.sigmoid(gates), 3, axis=1
        )

        current_branch_inputs = self.branch_inputs(
            inputs,
            previous_branch_states,
        )
        branch_outputs = []
        new_branch_states = []
        for index, (branch, branch_state, branch_input) in enumerate(
            zip(self.branches, previous_branch_states, current_branch_inputs)
        ):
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
            (tf.shape(inputs)[0], BRANCH_COUNT * BRANCH_OUTPUT_DIM),
        )
        output_gate = tf.sigmoid(
            tf.matmul(flattened_outputs, self.aggregated_weight)
            + self.aggregated_bias
        )
        cell_state = forget_gate * previous_cell + input_gate * candidate
        hidden = output_gate * tf.tanh(cell_state)
        return hidden, [hidden, cell_state] + new_branch_states

    def get_initial_state(self, batch_size, dtype=tf.float32):
        return [
            tf.zeros((batch_size, self.units), dtype=dtype),
            tf.zeros((batch_size, self.units), dtype=dtype),
            *[
                tf.zeros((batch_size, BRANCH_OUTPUT_DIM), dtype=dtype)
                for _ in range(BRANCH_COUNT)
            ],
        ]


class LayerNormEKANUnconstrainedNQS(tf.Module):
    """Autoregressive square-lattice NQS with no internal symmetry constraint."""

    def __init__(self, lattice_size: int, units: int = 128, seed: int = 101):
        super().__init__(name="LayerNormEKANUnconstrainedNQS")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)

        self.arm_id = "layernorm_ekan_unconstrained"
        self.units = units
        self.branch_count = BRANCH_COUNT
        self.sub_kan_input_dim = BRANCH_INPUT_DIM
        self.sub_kan_output_dim = BRANCH_OUTPUT_DIM
        self.internal_global_spin_flip_z2 = False
        self.global_spin_flip_z2 = False
        self.symmetry_scope = "none"
        self.use_marshall_phase = False
        self.h_symmetries_u1 = False
        self.l_symmetries_c4v = False
        self.spatial_parity = False
        self.legacy_spin_parity = False
        self.cell = UnconstrainedLayerNormEKANTKANCell(
            units=units,
            seed=seed,
            name="layernorm_ekan_tkan_cell",
        )
        self.probability_head = UnconstrainedDense(
            2,
            name="probability_head",
        )
        self.phase_head = UnconstrainedDense(2, name="phase_head")

        zero_input = tf.zeros((1, 2), tf.float32)
        self.cell(zero_input, self._zero_states(1), training=False)
        zero_hidden = tf.zeros((1, units), tf.float32)
        self.probability_head(zero_hidden)
        self.phase_head(zero_hidden)
        self.set_lattice(lattice_size)

    @property
    def trainable_variables(self):
        return (
            list(self.cell.trainable_variables)
            + list(self.probability_head.trainable_variables)
            + list(self.phase_head.trainable_variables)
        )

    @property
    def raw_parameter_count(self) -> int:
        return sum(
            int(np.prod(variable.shape)) for variable in self.trainable_variables
        )

    @property
    def parameter_count(self) -> int:
        return self.raw_parameter_count

    @property
    def analytical_raw_parameter_count(self) -> int:
        k = BRANCH_COUNT
        a = BRANCH_INPUT_DIM
        d = BRANCH_OUTPUT_DIM
        branch = a * a + a + 7 * a * d + d + 2 * a
        outside = 2 * k * d + 2 * k * a + k * a * d + 4
        return (
            3 * self.units * self.units
            + (14 + k * d) * self.units
            + outside
            + k * branch
        )

    @property
    def effective_parameter_count(self) -> int:
        return self.raw_parameter_count

    def set_lattice(self, lattice_size: int) -> None:
        self.L = lattice_size
        self.num_spins = lattice_size * lattice_size
        order = []
        for y in range(lattice_size):
            xs = (
                range(lattice_size)
                if y % 2 == 0
                else range(lattice_size - 1, -1, -1)
            )
            for x in xs:
                order.append(x * lattice_size + y)
        inverse = np.empty(self.num_spins, np.int32)
        inverse[np.asarray(order, np.int32)] = np.arange(
            self.num_spins,
            dtype=np.int32,
        )
        self.scan_indices = tf.constant(order, tf.int32)
        self.inverse_scan_indices = tf.constant(inverse, tf.int32)

    def _zero_states(self, batch_size):
        return self.cell.get_initial_state(batch_size, dtype=tf.float32)

    def _site_logits(self, hidden):
        return self.probability_head(hidden)

    def _site_phases(self, hidden):
        return tf.constant(np.pi, tf.float32) * tf.nn.softsign(
            self.phase_head(hidden)
        )

    def sample(self, num_samples):
        previous_spin = tf.zeros((num_samples, 2), tf.float32)
        states = self._zero_states(num_samples)
        sampled = tf.TensorArray(tf.float32, size=self.num_spins)

        def body(index, previous_spin, states, sampled):
            hidden, states = self.cell(previous_spin, states, training=False)
            spin = tf.reshape(
                tf.random.categorical(self._site_logits(hidden), 1),
                (-1,),
            )
            previous_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            sampled = sampled.write(index, tf.cast(spin, tf.float32))
            return index + 1, previous_spin, states, sampled

        _, _, _, sampled = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (tf.constant(0), previous_spin, states, sampled),
        )
        snake_samples = tf.transpose(sampled.stack(), (1, 0))
        return tf.gather(snake_samples, self.inverse_scan_indices, axis=1)

    def log_probsamps(self, samples):
        samples = tf.cast(samples, tf.int32)
        snake_samples = tf.gather(samples, self.scan_indices, axis=1)
        batch_size = tf.shape(samples)[0]
        previous_spin = tf.zeros((batch_size, 2), tf.float32)
        states = self._zero_states(batch_size)
        log_probabilities = tf.zeros((batch_size,), tf.float32)
        total_phases = tf.zeros((batch_size,), tf.float32)

        def body(
            index,
            previous_spin,
            states,
            log_probabilities,
            total_phases,
        ):
            hidden, states = self.cell(previous_spin, states, training=False)
            log_conditionals = tf.nn.log_softmax(
                self._site_logits(hidden),
                axis=1,
            )
            phases = self._site_phases(hidden)
            spin = snake_samples[:, index]
            log_probabilities += tf.gather(
                log_conditionals,
                spin,
                batch_dims=1,
            )
            total_phases += tf.gather(phases, spin, batch_dims=1)
            previous_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            return (
                index + 1,
                previous_spin,
                states,
                log_probabilities,
                total_phases,
            )

        _, _, _, log_probabilities, total_phases = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (
                tf.constant(0),
                previous_spin,
                states,
                log_probabilities,
                total_phases,
            ),
        )
        return log_probabilities, tf.complex(
            0.5 * log_probabilities,
            total_phases,
        )


def build_model(
    lattice_size: int = 10,
    units: int = 128,
    seed: int = 101,
) -> LayerNormEKANUnconstrainedNQS:
    return LayerNormEKANUnconstrainedNQS(lattice_size, units, seed)
