"""Full global-spin-flip Z2 counterpart of the wide SineKAN TKAN-NQS.

The parent is option 5: five shallow 4->8 SineKAN branches with grid size 8,
the corrected batch-major TKAN aggregation, a one-dimensional snake scan, and
two ordinary dense probability/phase heads.  This derivative preserves those
equations and raw tensor shapes while applying the finite-Z2 Reynolds operator
to every learned non-scalar map.

The non-identity physical action is ``s_i -> 1 - s_i`` at every fixed site.  It
does not reverse or otherwise permute lattice sites or the snake order.
"""

from __future__ import annotations

import random

import keras
import numpy as np
import tensorflow as tf


BRANCH_COUNT = 5
BRANCH_INPUT_DIM = 4
BRANCH_OUTPUT_DIM = 8
SINE_GRID_SIZE = 8
FORGET_BIAS_INITIAL_VALUE = 1.0


def swap_z2_pairs(values: tf.Tensor) -> tf.Tensor:
    """Apply the adjacent-pair regular-representation action on the last axis."""

    values = tf.convert_to_tensor(values)
    shape = tf.shape(values)
    paired = tf.reshape(values, tf.concat((shape[:-1], (-1, 2)), axis=0))
    return tf.reshape(tf.reverse(paired, axis=(-1,)), shape)


def tie_z2_pairs(values: tf.Tensor) -> tf.Tensor:
    """Reynolds-project last-axis vectors into invariant adjacent pairs."""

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


def project_z2_sine_kernel(
    raw: tf.Tensor,
    input_dim: int,
    grid_size: int,
    output_dim: int,
) -> tf.Tensor:
    """Project an input-major flattened SineKAN amplitude map."""

    raw = tf.convert_to_tensor(raw)
    blocks = tf.reshape(
        raw,
        (input_dim // 2, 2, grid_size, output_dim // 2, 2),
    )
    projected = 0.5 * (blocks + tf.reverse(blocks, axis=(1, 4)))
    return tf.reshape(projected, (input_dim * grid_size, output_dim))


def tie_z2_input_rows(raw: tf.Tensor, input_dim: int) -> tf.Tensor:
    """Tie adjacent input-coordinate rows without acting on trailing axes."""

    raw = tf.convert_to_tensor(raw)
    leading = tf.constant((input_dim // 2, 2), tf.int32)
    paired = tf.reshape(raw, tf.concat((leading, tf.shape(raw)[1:]), axis=0))
    means = tf.reduce_mean(paired, axis=1, keepdims=True)
    return tf.reshape(tf.repeat(means, repeats=2, axis=1), tf.shape(raw))


class Z2ProjectedDense(keras.layers.Layer):
    """Dense layer evaluated with projected kernel and invariant bias."""

    def __init__(self, units: int, kernel_initializer="glorot_uniform", **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.kernel_initializer = keras.initializers.get(kernel_initializer)

    def build(self, input_shape) -> None:
        input_dim = int(input_shape[-1])
        if input_dim % 2 or self.units % 2:
            raise ValueError("Z2ProjectedDense requires even input and output widths")
        self.kernel = self.add_weight(
            name="kernel",
            shape=(input_dim, self.units),
            initializer=self.kernel_initializer,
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


class Z2SineKANLayer(keras.layers.Layer):
    """Paper-faithful shallow SineKAN layer constrained to swap equivariance."""

    def __init__(
        self,
        units: int,
        grid_size: int = SINE_GRID_SIZE,
        is_first: bool = True,
        amplitude_seed: int = 101,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.units = units
        self.grid_size = grid_size
        self.is_first = is_first
        self.amplitude_seed = amplitude_seed

    def build(self, input_shape) -> None:
        self.input_dim = int(input_shape[-1])
        if self.input_dim % 2 or self.units % 2:
            raise ValueError("Z2SineKANLayer requires even input and output widths")

        grid_phase = np.linspace(0.0, np.pi, self.grid_size, dtype=np.float32)[
            None, :
        ]
        input_phase = np.linspace(0.0, np.pi, self.input_dim, dtype=np.float32)[
            :, None
        ]
        grid_phase_rng = np.random.default_rng(42)
        input_phase_rng = np.random.default_rng(42)
        phase = (
            grid_phase
            + input_phase
            + grid_phase_rng.uniform(size=(1, self.grid_size)).astype(np.float32)
            * (0.1 / self.grid_size)
            + input_phase_rng.uniform(size=(self.input_dim, 1)).astype(np.float32)
            * (0.1 / self.input_dim)
        )
        phase = phase.reshape(self.input_dim // 2, 2, self.grid_size)
        phase = np.repeat(phase.mean(axis=1, keepdims=True), 2, axis=1)
        phase = phase.reshape(self.input_dim, self.grid_size)
        self.phase = self.add_weight(
            name="phase",
            shape=(self.input_dim, self.grid_size),
            initializer=keras.initializers.Constant(phase),
            trainable=False,
        )

        exponent = 1 - int(self.is_first)
        frequency = np.arange(1, self.grid_size + 1, dtype=np.float32)
        frequency /= np.float32((self.grid_size + 1) ** exponent)
        frequency = np.broadcast_to(
            frequency[None, :], (self.input_dim, self.grid_size)
        ).copy()
        self.frequency = self.add_weight(
            name="frequency",
            shape=(self.input_dim, self.grid_size),
            initializer=keras.initializers.Constant(frequency),
            trainable=True,
        )
        self.amplitude_kernel = self.add_weight(
            name="amplitude_kernel",
            shape=(self.input_dim * self.grid_size, self.units),
            initializer=keras.initializers.LecunNormal(seed=self.amplitude_seed),
        )
        self.amplitude_bias = self.add_weight(
            name="amplitude_bias",
            shape=(self.units,),
            initializer="zeros",
        )
        super().build(input_shape)

    def call(self, inputs, training=False):
        del training
        sine_features = tf.sin(
            inputs[:, :, None]
            * tie_z2_input_rows(self.frequency, self.input_dim)[None, :, :]
            + self.phase[None, :, :]
        )
        flattened = tf.reshape(
            sine_features,
            (tf.shape(inputs)[0], self.input_dim * self.grid_size),
        )
        return (
            tf.matmul(
                flattened,
                project_z2_sine_kernel(
                    self.amplitude_kernel,
                    self.input_dim,
                    self.grid_size,
                    self.units,
                ),
            )
            + project_z2_bias(self.amplitude_bias)
        )


class FullZ2WideSineTKANCell(keras.layers.Layer):
    """Option-5 TKAN cell with projected branches and surrounding maps."""

    def __init__(self, units: int, seed: int = 101, **kwargs) -> None:
        super().__init__(**kwargs)
        if units % 2:
            raise ValueError("FullZ2WideSineTKANCell requires an even hidden width")
        self.units = units
        self.seed = seed
        self.sub_kan_input_dim = BRANCH_INPUT_DIM
        self.sub_kan_output_dim = BRANCH_OUTPUT_DIM
        self.state_size = [units, units] + [BRANCH_OUTPUT_DIM] * BRANCH_COUNT
        self.output_size = units
        self.branches = [
            Z2SineKANLayer(
                BRANCH_OUTPUT_DIM,
                grid_size=SINE_GRID_SIZE,
                is_first=True,
                amplitude_seed=seed + 100 + index,
                name=f"z2_sine_branch_{index}",
            )
            for index in range(BRANCH_COUNT)
        ]
        for index, branch in enumerate(self.branches):
            setattr(self, f"branch_{index}", branch)

    def build(self, input_shape) -> None:
        input_dim = int(input_shape[-1])
        if input_dim != 2:
            raise ValueError("The wide SineKAN NQS cell requires one-hot width 2")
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
                np.full(self.units, FORGET_BIAS_INITIAL_VALUE, np.float32),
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


class FullZ2WideSineTKANNQS(tf.Module):
    """Normalized snake-autoregressive even-Z2 wide SineKAN NQS."""

    symmetry_scope = "full_global_spin_flip"
    group_action = "fixed_site_bitwise_complement"
    z2_character = 1

    def __init__(self, lattice_size: int, units: int = 128, seed: int = 101):
        super().__init__(name="full_z2_wide_sine_tkan_nqs")
        if units % 2:
            raise ValueError("FullZ2WideSineTKANNQS requires an even hidden width")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)

        self.option_id = 5
        self.units = units
        self.sub_kan_input_dim = BRANCH_INPUT_DIM
        self.sub_kan_output_dim = BRANCH_OUTPUT_DIM
        self.cell = FullZ2WideSineTKANCell(
            units=units,
            seed=seed,
            name="full_z2_wide_sine_tkan_cell",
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
        return 3 * self.units * self.units + 54 * self.units + 1_764

    @property
    def effective_parameter_count(self) -> int:
        return 3 * self.units * self.units // 2 + 27 * self.units + 882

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
    return FullZ2WideSineTKANNQS(lattice_size, units, seed)
