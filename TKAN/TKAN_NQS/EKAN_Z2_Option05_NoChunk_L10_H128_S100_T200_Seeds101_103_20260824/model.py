"""Autoregressive snake-TKAN NQS models with Z(2)-equivariant EKAN branches."""

import random

import keras
import numpy as np
import tensorflow as tf

from z2_ekan import Z2EKAN, project_z2_bias, project_z2_matrix


_BRANCH_COUNT = 5
_BRANCH_INPUT_DIM = 4
_BRANCH_OUTPUT_DIM = 8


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


class _Z2EKANTKANCell(keras.layers.Layer):
    """Option-5 TKAN recurrence with five independent Z(2) EKAN branches."""

    def __init__(self, units, fully_equivariant, seed, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.fully_equivariant = fully_equivariant
        self.seed = seed
        self.sub_kan_input_dim = _BRANCH_INPUT_DIM
        self.sub_kan_output_dim = _BRANCH_OUTPUT_DIM
        self.state_size = [units, units] + [
            self.sub_kan_output_dim for _ in range(_BRANCH_COUNT)
        ]
        self.output_size = units
        self.branches = [
            Z2EKAN(
                input_pairs=self.sub_kan_input_dim // 2,
                output_pairs=self.sub_kan_output_dim // 2,
                grid_size=3,
                spline_order=3,
                grid_eps=1.0,
                seed=seed + 100 + index,
                name=f"z2_ekan_branch_{index}",
            )
            for index in range(_BRANCH_COUNT)
        ]
        for index, branch in enumerate(self.branches):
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
            shape=(_BRANCH_COUNT, 2 * self.sub_kan_output_dim),
            initializer=recurrent_initializer,
        )
        self.sub_tkan_recurrent_kernel_inputs = self.add_weight(
            name="sub_tkan_recurrent_kernel_inputs",
            shape=(
                _BRANCH_COUNT,
                input_dim,
                self.sub_kan_input_dim,
            ),
            initializer=recurrent_initializer,
        )
        self.sub_tkan_recurrent_kernel_states = self.add_weight(
            name="sub_tkan_recurrent_kernel_states",
            shape=(
                _BRANCH_COUNT,
                self.sub_kan_output_dim,
                self.sub_kan_input_dim,
            ),
            initializer=recurrent_initializer,
        )
        self.aggregated_weight = self.add_weight(
            name="aggregated_weight",
            shape=(
                _BRANCH_COUNT * self.sub_kan_output_dim,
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
        gates += tf.matmul(
            previous_hidden, self._matrix(self.recurrent_kernel)
        )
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
            zip(
                self.branches,
                previous_branch_states,
                current_branch_inputs,
            )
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
                _BRANCH_COUNT * self.sub_kan_output_dim,
            ),
        )
        output_gate = tf.sigmoid(
            tf.matmul(
                flattened_outputs,
                self._matrix(self.aggregated_weight),
            )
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
                for _ in range(_BRANCH_COUNT)
            ],
        ]


class _BaseZ2EKANTKANNQS(tf.Module):
    """Shared option-5 autoregressive NQS interface."""

    symmetry_scope = None
    fully_z2_equivariant = None

    def __init__(self, lattice_size, units=128, seed=101):
        super().__init__(name=self.__class__.__name__)
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)

        self.units = units
        self.sub_kan_input_dim = _BRANCH_INPUT_DIM
        self.sub_kan_output_dim = _BRANCH_OUTPUT_DIM
        self.cell = _Z2EKANTKANCell(
            units=units,
            fully_equivariant=self.fully_z2_equivariant,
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
    def parameter_count(self):
        return sum(
            int(np.prod(variable.shape)) for variable in self.trainable_variables
        )

    @property
    def effective_parameter_count(self):
        if self.fully_z2_equivariant:
            return 3 * self.units * self.units // 2 + 27 * self.units + 772
        return 3 * self.units * self.units + 54 * self.units + 914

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

    def log_probsamps(self, samples):
        log_probabilities, total_phases = self._raw_log_amplitudes(samples)
        return log_probabilities, tf.complex(
            0.5 * log_probabilities, total_phases
        )

    def update_grids_from_samples(self, samples):
        samples = tf.cast(samples, tf.int32)
        snake_samples = tf.gather(samples, self.scan_indices, axis=1)
        batch_size = tf.shape(samples)[0]
        previous_spin = tf.zeros((batch_size, 2), tf.float32)
        states = self._zero_states(batch_size)
        collected_inputs = [[] for _ in range(_BRANCH_COUNT)]

        for index in range(self.num_spins):
            branch_inputs = self.cell.branch_inputs(
                previous_spin, states[2:]
            )
            for branch_index, branch_input in enumerate(branch_inputs):
                collected_inputs[branch_index].append(branch_input)
            _, states = self.cell(previous_spin, states, training=False)
            spin = snake_samples[:, index]
            previous_spin = tf.one_hot(spin, 2, dtype=tf.float32)

        for branch, site_inputs in zip(self.cell.branches, collected_inputs):
            batch_major_inputs = tf.stack(site_inputs, axis=1)
            branch.update_grid_from_samples(
                tf.reshape(
                    batch_major_inputs,
                    (-1, self.sub_kan_input_dim),
                )
            )


class DropInZ2EKANTKANNQS(_BaseZ2EKANTKANNQS):
    """Option-5-compatible TKAN whose EKAN branches alone are equivariant."""

    symmetry_scope = "branch_only"
    fully_z2_equivariant = False


class FullyZ2EquivariantEKANTKANNQS(_BaseZ2EKANTKANNQS):
    """TKAN with a regular-representation constraint on every learned map."""

    symmetry_scope = "full_global_spin_flip"
    fully_z2_equivariant = True
