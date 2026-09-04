"""Full global-spin-flip Z2 counterpart of wide B-spline TKAN-NQS.

The parent uses five KANLinear branches with common dimensions 4->8 and spline
orders 0, 1, 2, 3, and 4.  Each branch applies last-axis LayerNorm, a ReLU base
path, a Cox--de Boor B-spline path, and sums the two outputs.  This derivative
preserves those equations and raw tensor shapes while constraining every
non-scalar map with the finite-Z2 Reynolds operator.

The physical action is the global fixed-site spin flip ``s_i -> 1 - s_i``.
Neither lattice sites nor the snake order are permuted.
"""

from __future__ import annotations

import random

import keras
import numpy as np
import tensorflow as tf


BRANCH_COUNT = 5
BRANCH_INPUT_DIM = 4
BRANCH_OUTPUT_DIM = 8
GRID_SIZE = 3
SPLINE_ORDERS = (0, 1, 2, 3, 4)
LAYER_NORM_EPSILON = 1e-3
FORGET_BIAS_INITIAL_VALUE = 1.0


def swap_z2_pairs(values: tf.Tensor) -> tf.Tensor:
    values = tf.convert_to_tensor(values)
    shape = tf.shape(values)
    paired = tf.reshape(values, tf.concat((shape[:-1], (-1, 2)), axis=0))
    return tf.reshape(tf.reverse(paired, axis=(-1,)), shape)


def tie_z2_pairs(values: tf.Tensor) -> tf.Tensor:
    values = tf.convert_to_tensor(values)
    shape = tf.shape(values)
    pairs = tf.reshape(values, tf.concat((shape[:-1], (-1, 2)), axis=0))
    means = tf.reduce_mean(pairs, axis=-1, keepdims=True)
    return tf.reshape(tf.repeat(means, repeats=2, axis=-1), shape)


def project_z2_matrix(raw: tf.Tensor) -> tf.Tensor:
    """Project an input-major matrix between adjacent-pair regular reps."""

    raw = tf.convert_to_tensor(raw)
    shape = tf.shape(raw)
    blocks = tf.reshape(raw, (shape[0] // 2, 2, shape[1] // 2, 2))
    projected = 0.5 * (blocks + tf.reverse(blocks, axis=(1, 3)))
    return tf.reshape(projected, shape)


def project_z2_bias(raw: tf.Tensor) -> tf.Tensor:
    return tie_z2_pairs(raw)


def project_z2_basis_kernel(
    raw: tf.Tensor,
    input_dim: int,
    basis_count: int,
    output_dim: int,
) -> tf.Tensor:
    """Project flattened ``[input,basis] -> output`` spline weights."""

    raw = tf.convert_to_tensor(raw)
    blocks = tf.reshape(
        raw,
        (input_dim // 2, 2, basis_count, output_dim // 2, 2),
    )
    projected = 0.5 * (blocks + tf.reverse(blocks, axis=(1, 4)))
    return tf.reshape(projected, (input_dim * basis_count, output_dim))


def tie_z2_input_rows(raw: tf.Tensor, input_dim: int) -> tf.Tensor:
    leading = tf.constant((input_dim // 2, 2), tf.int32)
    paired = tf.reshape(raw, tf.concat((leading, tf.shape(raw)[1:]), axis=0))
    means = tf.reduce_mean(paired, axis=1, keepdims=True)
    return tf.reshape(tf.repeat(means, repeats=2, axis=1), tf.shape(raw))


class Z2PairLayerNorm(keras.layers.Layer):
    """KANLinear LayerNorm with pair-tied trainable affine parameters."""

    def __init__(self, epsilon: float = LAYER_NORM_EPSILON, **kwargs) -> None:
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def build(self, input_shape) -> None:
        dimension = int(input_shape[-1])
        if dimension % 2:
            raise ValueError("Z2PairLayerNorm requires an even feature width")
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

    def call(self, inputs):
        inputs = tf.cast(inputs, self.compute_dtype)
        mean, variance = tf.nn.moments(inputs, axes=(-1,), keepdims=True)
        normalized = (inputs - mean) * tf.math.rsqrt(variance + self.epsilon)
        return normalized * project_z2_bias(self.gamma) + project_z2_bias(self.beta)


class Z2ProjectedDense(keras.layers.Layer):
    def __init__(self, units: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape) -> None:
        input_dim = int(input_shape[-1])
        if input_dim % 2 or self.units % 2:
            raise ValueError("Z2ProjectedDense requires even input and output widths")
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


class Z2KANLinear(keras.layers.Layer):
    """Exact KANLinear branch equations with full adjacent-pair equivariance."""

    def __init__(
        self,
        units: int,
        grid_size: int = GRID_SIZE,
        spline_order: int = 3,
        grid_range=(-1.0, 1.0),
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.units = units
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.grid_range = tuple(grid_range)
        self.basis_count = grid_size + spline_order
        self.layer_norm = Z2PairLayerNorm(name="layer_norm")
        self.dropout = keras.layers.Dropout(0.0)

    def build(self, input_shape) -> None:
        self.input_dim = int(input_shape[-1])
        if self.input_dim % 2 or self.units % 2:
            raise ValueError("Z2KANLinear requires even input and output widths")
        step = (self.grid_range[1] - self.grid_range[0]) / self.grid_size
        start = self.grid_range[0] - self.spline_order * step
        stop = self.grid_range[0] + (self.grid_size + self.spline_order) * step
        knot_count = self.grid_size + 2 * self.spline_order + 1
        grid = np.linspace(start, stop, knot_count, dtype=np.float32)
        grid = np.tile(grid, (self.input_dim, 1))[None, :, :]
        self.grid = self.add_weight(
            name="grid",
            shape=grid.shape,
            initializer=keras.initializers.Constant(grid),
            trainable=False,
        )
        self.base_weight = self.add_weight(
            name="base_weight",
            shape=(self.input_dim, self.units),
            initializer="glorot_uniform",
        )
        self.base_bias = self.add_weight(
            name="base_bias",
            shape=(self.units,),
            initializer="zeros",
        )
        self.spline_weight = self.add_weight(
            name="spline_weight",
            shape=(self.input_dim * self.basis_count, self.units),
            initializer="glorot_uniform",
        )
        self.layer_norm.build((None, self.input_dim))
        super().build(input_shape)

    def tied_grid(self) -> tf.Tensor:
        return tie_z2_input_rows(self.grid[0], self.input_dim)[None, :, :]

    def b_splines(self, inputs: tf.Tensor) -> tf.Tensor:
        inputs = tf.convert_to_tensor(inputs)
        x_expanded = inputs[:, :, None]
        grid = tf.cast(self.tied_grid(), inputs.dtype)
        bases = tf.cast(
            (x_expanded >= grid[..., :-1]) & (x_expanded < grid[..., 1:]),
            inputs.dtype,
        )
        for order in range(1, self.spline_order + 1):
            left_denominator = grid[..., order:-1] - grid[..., : -(order + 1)]
            right_denominator = grid[..., order + 1 :] - grid[..., 1:-order]
            left = (x_expanded - grid[..., : -(order + 1)]) / left_denominator
            right = (grid[..., order + 1 :] - x_expanded) / right_denominator
            bases = left * bases[..., :-1] + right * bases[..., 1:]
        return tf.reshape(bases, (tf.shape(inputs)[0], -1))

    def call(self, inputs, training=False):
        inputs = tf.cast(inputs, self.compute_dtype)
        normalized = self.layer_norm(inputs)
        base_output = tf.matmul(
            tf.nn.relu(normalized),
            project_z2_matrix(self.base_weight),
        ) + project_z2_bias(self.base_bias)
        spline_output = tf.matmul(
            self.b_splines(normalized),
            project_z2_basis_kernel(
                self.spline_weight,
                self.input_dim,
                self.basis_count,
                self.units,
            ),
        )
        return self.dropout(base_output, training=training) + self.dropout(
            spline_output, training=training
        )


class FullZ2WideBSplineTKANCell(keras.layers.Layer):
    """Wide B-spline TKAN cell with branches and surrounding maps projected."""

    def __init__(self, units: int, seed: int = 101, **kwargs) -> None:
        super().__init__(**kwargs)
        if units % 2:
            raise ValueError("FullZ2WideBSplineTKANCell requires even H")
        self.units = units
        self.seed = seed
        self.sub_kan_input_dim = BRANCH_INPUT_DIM
        self.sub_kan_output_dim = BRANCH_OUTPUT_DIM
        self.state_size = [units, units] + [BRANCH_OUTPUT_DIM] * BRANCH_COUNT
        self.output_size = units
        self.branches = [
            Z2KANLinear(
                BRANCH_OUTPUT_DIM,
                grid_size=GRID_SIZE,
                spline_order=order,
                name=f"z2_bspline_branch_{index}",
            )
            for index, order in enumerate(SPLINE_ORDERS)
        ]
        for index, branch in enumerate(self.branches):
            setattr(self, f"branch_{index}", branch)

    def build(self, input_shape) -> None:
        input_dim = int(input_shape[-1])
        if input_dim != 2:
            raise ValueError("The wide B-spline NQS cell requires one-hot width 2")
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

    def call(self, inputs, states, training=False):
        previous_hidden = states[0]
        previous_cell = states[1]
        previous_branch_states = states[2:]

        gates = tf.matmul(inputs, project_z2_matrix(self.kernel))
        gates += tf.matmul(
            previous_hidden, project_z2_matrix(self.recurrent_kernel)
        )
        gates += project_z2_bias(self.bias)
        input_gate, forget_gate, candidate = tf.split(
            tf.sigmoid(gates), 3, axis=1
        )

        branch_outputs = []
        new_branch_states = []
        for index, (branch, branch_state) in enumerate(
            zip(self.branches, previous_branch_states)
        ):
            branch_input = tf.matmul(
                inputs,
                project_z2_matrix(self.sub_tkan_recurrent_kernel_inputs[index]),
            )
            branch_input += tf.matmul(
                branch_state,
                project_z2_matrix(self.sub_tkan_recurrent_kernel_states[index]),
            )
            branch_output = branch(branch_input, training=training)
            output_coefficient, state_coefficient = tf.split(
                self.sub_tkan_kernel[index], 2, axis=0
            )
            new_branch_state = (
                project_z2_bias(output_coefficient) * branch_output
                + project_z2_bias(state_coefficient) * branch_state
            )
            branch_outputs.append(branch_output)
            new_branch_states.append(new_branch_state)

        flattened_outputs = tf.reshape(
            tf.transpose(tf.stack(branch_outputs, axis=0), perm=(1, 0, 2)),
            (tf.shape(inputs)[0], BRANCH_COUNT * BRANCH_OUTPUT_DIM),
        )
        output_gate = tf.sigmoid(
            tf.matmul(
                flattened_outputs,
                project_z2_matrix(self.aggregated_weight),
            )
            + project_z2_bias(self.aggregated_bias)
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


class FullZ2WideBSplineTKANNQS(tf.Module):
    """Normalized snake-autoregressive even-Z2 wide B-spline NQS."""

    symmetry_scope = "full_global_spin_flip"
    group_action = "fixed_site_bitwise_complement"
    z2_character = 1

    def __init__(self, lattice_size: int, units: int = 128, seed: int = 101):
        super().__init__(name="full_z2_wide_bspline_tkan_nqs")
        if units % 2:
            raise ValueError("FullZ2WideBSplineTKANNQS requires an even H")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)

        self.option_id = 2
        self.units = units
        self.sub_kan_input_dim = BRANCH_INPUT_DIM
        self.sub_kan_output_dim = BRANCH_OUTPUT_DIM
        self.cell = FullZ2WideBSplineTKANCell(
            units=units,
            seed=seed,
            name="full_z2_wide_bspline_tkan_cell",
        )
        self.probability_head = Z2ProjectedDense(2, name="probability_head")
        self.phase_head = Z2ProjectedDense(2, name="phase_head")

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
        return sum(int(np.prod(variable.shape)) for variable in self.trainable_variables)

    @property
    def parameter_count(self) -> int:
        return self.raw_parameter_count

    @property
    def analytical_raw_parameter_count(self) -> int:
        return 3 * self.units * self.units + 54 * self.units + 1_324

    @property
    def effective_parameter_count(self) -> int:
        return 3 * self.units * self.units // 2 + 27 * self.units + 662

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
            self.num_spins, dtype=np.int32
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
            hidden, states = self.cell(previous_spin, states, training=False)
            log_conditionals = tf.nn.log_softmax(self._site_logits(hidden), axis=1)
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

    def log_probsamps(self, samples):
        log_probabilities, total_phases = self._raw_log_amplitudes(samples)
        return log_probabilities, tf.complex(
            0.5 * log_probabilities,
            total_phases,
        )


def build_model(lattice_size: int = 10, units: int = 128, seed: int = 101):
    return FullZ2WideBSplineTKANNQS(lattice_size, units, seed)
