"""Isolated Z2-EKAN/TKAN models for the 500-step ablation study."""

import random
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


_VERIFIED_EKAN_DIR = (
    Path(__file__).resolve().parents[1]
    / (
        "EKAN_Z2_Option05_NoCh"
        "unk_L10_H128_S100_T200_Seeds101_103_20260824"
    )
)
sys.path.insert(0, str(_VERIFIED_EKAN_DIR))

from ekan_tf import EKANLiftTF, cox_de_boor_basis  # noqa: E402
from z2_ekan import (  # noqa: E402
    Z2EKAN,
    Z2EKANLayer,
    _z2_actions,
    project_z2_bias,
    project_z2_matrix,
)
sys.path.pop(0)


_ARM_SPECS = {
    "z2_1branch_dropin": (1, 2, 2, False, False, False, False),
    "z2_1branch_full": (1, 2, 2, True, False, False, False),
    "z2_5branch_full": (5, 4, 8, True, False, False, False),
    "z2_5branch_layernorm": (5, 4, 8, True, True, False, False),
    "z2_5branch_pure_basis": (5, 4, 8, True, False, True, False),
    "z2_5branch_marshall": (5, 4, 8, True, False, False, True),
}


class Z2EquivariantLayerNorm(keras.layers.Layer):
    """Last-axis LayerNorm with trainable adjacent-pair-tied affine terms."""

    def __init__(self, epsilon=1e-3, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def build(self, input_shape):
        dimension = int(input_shape[-1])
        self.raw_gamma = self.add_weight(
            name="raw_gamma",
            shape=(dimension,),
            initializer="ones",
        )
        self.raw_beta = self.add_weight(
            name="raw_beta",
            shape=(dimension,),
            initializer="zeros",
        )
        super().build(input_shape)

    def call(self, inputs):
        inputs = tf.cast(inputs, self.compute_dtype)
        mean, variance = tf.nn.moments(inputs, axes=(-1,), keepdims=True)
        normalized = (inputs - mean) * tf.math.rsqrt(variance + self.epsilon)
        return (
            normalized * project_z2_bias(self.raw_gamma)
            + project_z2_bias(self.raw_beta)
        )


class _PureBasisZ2EKANLayer(Z2EKANLayer):
    """Permutation-Z2 EKAN layer using bases without the paper x gate."""

    def basis_activations(self, inputs, grid=None):
        inputs = tf.cast(inputs, self.compute_dtype)
        grid = self.grid if grid is None else grid
        gate_values = tf.gather(inputs, self._unique_gate_indices_tf, axis=1)
        splines = cox_de_boor_basis(gate_values, grid, self.spline_order)
        silu = tf.nn.silu(gate_values)[:, :, None]
        gate_bases = tf.concat((splines, silu), axis=2)
        feature_bases = tf.gather(gate_bases, self._gate_inverse_tf, axis=1)
        return tf.transpose(feature_bases, (0, 2, 1))


class _ModifiedZ2EKAN(keras.layers.Layer):
    """Z2 EKAN branch with exactly one requested activation ablation."""

    def __init__(
        self,
        input_pairs,
        output_pairs,
        use_layernorm,
        use_pure_basis,
        seed,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.input_pairs = input_pairs
        self.output_pairs = output_pairs
        self.input_dim = 2 * input_pairs
        self.output_dim = 2 * output_pairs
        actions = _z2_actions(input_pairs)
        self.lift = EKANLiftTF(
            input_dim=self.input_dim,
            output_dim=self.input_dim,
            input_actions=actions,
            output_actions=actions,
            seed=seed,
            name="lift",
        )
        layer_type = _PureBasisZ2EKANLayer if use_pure_basis else Z2EKANLayer
        self.layer = layer_type(
            input_pairs=input_pairs,
            output_pairs=output_pairs,
            grid_size=3,
            spline_order=3,
            grid_eps=1.0,
            seed=seed + 1,
            name="ekan_layer",
        )
        self.normalization = (
            Z2EquivariantLayerNorm(name="z2_layer_norm")
            if use_layernorm
            else None
        )

    @property
    def grid(self):
        return self.layer.grid

    def build(self, input_shape):
        self.lift.build(input_shape)
        if self.normalization is not None:
            self.normalization.build((None, self.input_dim))
        self.layer.build((None, self.input_dim))
        super().build(input_shape)

    def call(self, inputs, training=False):
        del training
        values = self.lift(inputs)
        if self.normalization is not None:
            values = self.normalization(values)
        return self.layer(values)[:, : self.output_dim]


class _ProjectedDense(keras.layers.Layer):
    """Dense map projected between adjacent-pair regular representations."""

    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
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

    def call(self, inputs):
        return (
            tf.matmul(inputs, project_z2_matrix(self.kernel))
            + project_z2_bias(self.bias)
        )


class _AblationZ2TKANCell(keras.layers.Layer):
    """Generalized TKAN recurrence preserving the verified cell equations."""

    def __init__(
        self,
        units,
        branch_count,
        branch_input_dim,
        branch_output_dim,
        fully_equivariant,
        use_layernorm,
        use_pure_basis,
        seed,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.units = units
        self.branch_count = branch_count
        self.sub_kan_input_dim = branch_input_dim
        self.sub_kan_output_dim = branch_output_dim
        self.fully_equivariant = fully_equivariant
        self.state_size = [units, units] + [
            branch_output_dim for _ in range(branch_count)
        ]
        self.output_size = units
        self.branches = []
        for index in range(branch_count):
            branch_seed = seed + 100 + index
            if use_layernorm or use_pure_basis:
                branch = _ModifiedZ2EKAN(
                    input_pairs=branch_input_dim // 2,
                    output_pairs=branch_output_dim // 2,
                    use_layernorm=use_layernorm,
                    use_pure_basis=use_pure_basis,
                    seed=branch_seed,
                    name=f"z2_ekan_branch_{index}",
                )
            else:
                branch = Z2EKAN(
                    input_pairs=branch_input_dim // 2,
                    output_pairs=branch_output_dim // 2,
                    grid_size=3,
                    spline_order=3,
                    grid_eps=1.0,
                    seed=branch_seed,
                    name=f"z2_ekan_branch_{index}",
                )
            self.branches.append(branch)
            setattr(self, f"branch_{index}", branch)

    def build(self, input_shape):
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
            shape=(self.branch_count, 2 * self.sub_kan_output_dim),
            initializer=recurrent_initializer,
        )
        self.sub_tkan_recurrent_kernel_inputs = self.add_weight(
            name="sub_tkan_recurrent_kernel_inputs",
            shape=(
                self.branch_count,
                input_dim,
                self.sub_kan_input_dim,
            ),
            initializer=recurrent_initializer,
        )
        self.sub_tkan_recurrent_kernel_states = self.add_weight(
            name="sub_tkan_recurrent_kernel_states",
            shape=(
                self.branch_count,
                self.sub_kan_output_dim,
                self.sub_kan_input_dim,
            ),
            initializer=recurrent_initializer,
        )
        self.aggregated_weight = self.add_weight(
            name="aggregated_weight",
            shape=(
                self.branch_count * self.sub_kan_output_dim,
                self.units,
            ),
            initializer="glorot_uniform",
        )
        self.aggregated_bias = self.add_weight(
            name="aggregated_bias",
            shape=(self.units,),
            initializer="zeros",
        )
        for branch in self.branches:
            branch.build((None, self.sub_kan_input_dim))
        super().build(input_shape)

    def _matrix(self, matrix):
        if self.fully_equivariant:
            return project_z2_matrix(matrix)
        return matrix

    def _bias(self, bias):
        if self.fully_equivariant:
            return project_z2_bias(bias)
        return bias

    def branch_inputs(self, inputs, branch_states):
        projected_inputs = []
        for index, branch_state in enumerate(branch_states):
            input_projection = self._matrix(
                self.sub_tkan_recurrent_kernel_inputs[index]
            )
            state_projection = self._matrix(
                self.sub_tkan_recurrent_kernel_states[index]
            )
            branch_input = tf.matmul(inputs, input_projection)
            branch_input += tf.matmul(branch_state, state_projection)
            projected_inputs.append(branch_input)
        return projected_inputs

    def call(self, inputs, states, training=False):
        previous_hidden = states[0]
        previous_cell = states[1]
        previous_branch_states = states[2:]

        gates = tf.matmul(inputs, self._matrix(self.kernel))
        gates += tf.matmul(previous_hidden, self._matrix(self.recurrent_kernel))
        gates += self._bias(self.bias)
        input_gate, forget_gate, candidate = tf.split(
            tf.sigmoid(gates), 3, axis=1
        )

        current_branch_inputs = self.branch_inputs(
            inputs, previous_branch_states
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
            output_coefficient = self._bias(output_coefficient)
            state_coefficient = self._bias(state_coefficient)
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
                self.branch_count * self.sub_kan_output_dim,
            ),
        )
        output_gate = tf.sigmoid(
            tf.matmul(flattened_outputs, self._matrix(self.aggregated_weight))
            + self._bias(self.aggregated_bias)
        )
        cell_state = forget_gate * previous_cell + input_gate * candidate
        hidden = output_gate * tf.tanh(cell_state)
        return hidden, [hidden, cell_state] + new_branch_states

    def get_initial_state(self, batch_size, dtype=tf.float32):
        return [
            tf.zeros((batch_size, self.units), dtype=dtype),
            tf.zeros((batch_size, self.units), dtype=dtype),
            *[
                tf.zeros(
                    (batch_size, self.sub_kan_output_dim), dtype=dtype
                )
                for _ in range(self.branch_count)
            ],
        ]


class AblationZ2TKANNQS(tf.Module):
    """Public six-arm Z2-EKAN/TKAN ablation model."""

    def __init__(self, arm_id, lattice_size, units=128, seed=101):
        super().__init__(name="AblationZ2TKANNQS")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)

        (
            self.branch_count,
            self.sub_kan_input_dim,
            self.sub_kan_output_dim,
            self.fully_z2_equivariant,
            self.use_layernorm,
            self.use_pure_basis,
            self.use_marshall_phase,
        ) = _ARM_SPECS[arm_id]
        self.arm_id = arm_id
        self.units = units
        self.symmetry_scope = (
            "full_global_spin_flip"
            if self.fully_z2_equivariant
            else "branch_only"
        )
        self.cell = _AblationZ2TKANCell(
            units=units,
            branch_count=self.branch_count,
            branch_input_dim=self.sub_kan_input_dim,
            branch_output_dim=self.sub_kan_output_dim,
            fully_equivariant=self.fully_z2_equivariant,
            use_layernorm=self.use_layernorm,
            use_pure_basis=self.use_pure_basis,
            seed=seed,
            name="z2_ekan_tkan_cell",
        )
        if self.fully_z2_equivariant:
            self.probability_head = _ProjectedDense(
                2, name="probability_head"
            )
            self.phase_head = _ProjectedDense(2, name="phase_head")
        else:
            self.probability_head = keras.layers.Dense(
                2, name="probability_head"
            )
            self.phase_head = keras.layers.Dense(2, name="phase_head")

        zero_input = tf.zeros((1, 2), tf.float32)
        self.cell(zero_input, self._zero_states(1), training=False)
        zero_hidden = tf.zeros((1, self.units), tf.float32)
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
    def raw_parameter_count(self):
        return sum(
            int(np.prod(variable.shape)) for variable in self.trainable_variables
        )

    @property
    def parameter_count(self):
        return self.raw_parameter_count

    @property
    def analytical_raw_parameter_count(self):
        k = self.branch_count
        a = self.sub_kan_input_dim
        d = self.sub_kan_output_dim
        branch = a * a + a + 7 * a * d + d
        if self.use_layernorm:
            branch += 2 * a
        outside = 2 * k * d + 2 * k * a + k * a * d + 4
        return 3 * self.units * self.units + (14 + k * d) * self.units + outside + k * branch

    @property
    def effective_parameter_count(self):
        k = self.branch_count
        a = self.sub_kan_input_dim
        d = self.sub_kan_output_dim
        branch = (a * a + a + 7 * a * d + d) // 2
        if self.use_layernorm:
            branch += a
        if self.fully_z2_equivariant:
            outside = k * d + k * a + k * a * d // 2 + 2
            return (
                3 * self.units * self.units // 2
                + (7 + k * d // 2) * self.units
                + outside
                + k * branch
            )
        outside = 2 * k * d + 2 * k * a + k * a * d + 4
        return (
            3 * self.units * self.units
            + (14 + k * d) * self.units
            + outside
            + k * branch
        )

    def set_lattice(self, lattice_size):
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
            self.num_spins, dtype=np.int32
        )
        a_sublattice = [
            x * lattice_size + y
            for x in range(lattice_size)
            for y in range(lattice_size)
            if (x + y) % 2 == 0
        ]
        self.scan_indices = tf.constant(order, tf.int32)
        self.inverse_scan_indices = tf.constant(inverse, tf.int32)
        self.a_sublattice_indices = tf.constant(a_sublattice, tf.int32)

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
            hidden, states = self.cell(
                previous_spin, states, training=False
            )
            spin = tf.reshape(
                tf.random.categorical(self._site_logits(hidden), 1), (-1,)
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

    def _raw_log_amplitudes(self, samples):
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
            hidden, states = self.cell(
                previous_spin, states, training=False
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
        return log_probabilities, total_phases

    def _marshall_phase(self, samples):
        down_on_a = tf.reduce_sum(
            1
            - tf.gather(
                tf.cast(samples, tf.int32),
                self.a_sublattice_indices,
                axis=1,
            ),
            axis=1,
        )
        parity = tf.cast(tf.math.floormod(down_on_a, 2), tf.float32)
        return tf.constant(np.pi, tf.float32) * parity

    def log_probsamps(self, samples):
        log_probabilities, total_phases = self._raw_log_amplitudes(samples)
        if self.use_marshall_phase:
            total_phases += self._marshall_phase(samples)
        return log_probabilities, tf.complex(
            0.5 * log_probabilities, total_phases
        )
