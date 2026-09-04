"""Square-modulus SineGRU NQS variants with spatially stored branch states."""

import numpy as np
import keras
import tensorflow as tf

from SineGRU import PeriodicSineGRUNQS
from SineGRU.model import (
    BRANCH_INPUT_DIM,
    BRANCH_OUTPUT_DIM,
    GRID_SIZE,
    HIDDEN_UNITS,
    LOCAL_SPIN_DIM,
    NUM_BRANCHES,
    SPIN_CONTEXT_DIM,
    SineGRUCell,
)


class SpatialQSineGRUCell(SineGRUCell):
    """SineGRU cell whose branch states arrive from spatial neighbour slots."""

    def __init__(self, q_mode, seed=101, **kwargs):
        super().__init__(seed=seed, **kwargs)
        self.q_mode = q_mode
        self.q_directions = 2 if q_mode == "two_dir" else 4

    def build(self, input_shape):
        if self.q_mode != "avg4":
            additional_kernels = []
            additional_coefficients = []
            for direction in range(1, self.q_directions):
                kernel = self.add_weight(
                    name=f"branch_state_kernel_direction_{direction}",
                    shape=(
                        self.num_branches,
                        self.branch_output_dim,
                        self.branch_input_dim,
                    ),
                    initializer=keras.initializers.GlorotUniform(
                        seed=self.seed + 10 + direction
                    ),
                )
                coefficient = self.add_weight(
                    name=f"branch_state_coefficient_direction_{direction}",
                    shape=(
                        self.num_branches,
                        self.branch_output_dim,
                    ),
                    initializer=keras.initializers.GlorotUniform(
                        seed=self.seed + 20 + direction
                    ),
                )
                additional_kernels.append(kernel)
                additional_coefficients.append(coefficient)
            self.additional_branch_state_kernels = tuple(additional_kernels)
            self.additional_branch_state_coefficients = tuple(
                additional_coefficients
            )
        super().build(input_shape)

    def branch_forward_spatial(
        self,
        spin_context,
        q_neighbours,
        training=False,
    ):
        active_neighbours = (
            q_neighbours[:2]
            if self.q_mode == "two_dir"
            else q_neighbours
        )
        branch_outputs = []
        new_branch_states = []
        for index, branch in enumerate(self.branches):
            directional_states = [
                neighbour[:, index, :]
                for neighbour in active_neighbours
            ]
            branch_input = tf.matmul(
                spin_context,
                self.branch_spin_kernel[index],
            )
            if self.q_mode == "avg4":
                carried_state = tf.reduce_mean(
                    tf.stack(directional_states, axis=0),
                    axis=0,
                )
                branch_input += tf.matmul(
                    carried_state,
                    self.branch_state_kernel[index],
                )
            else:
                branch_input += tf.matmul(
                    directional_states[0],
                    self.branch_state_kernel[index],
                )
                for direction in range(1, self.q_directions):
                    branch_input += tf.matmul(
                        directional_states[direction],
                        self.additional_branch_state_kernels[direction - 1][
                            index
                        ],
                    )
            branch_output = branch(branch_input, training=training)
            output_coefficient, first_state_coefficient = tf.split(
                self.branch_state_coefficients[index],
                2,
                axis=0,
            )
            if self.q_mode == "avg4":
                new_branch_state = (
                    output_coefficient * branch_output
                    + first_state_coefficient * carried_state
                )
            else:
                new_branch_state = (
                    output_coefficient * branch_output
                    + first_state_coefficient * directional_states[0]
                )
                for direction in range(1, self.q_directions):
                    new_branch_state += (
                        self.additional_branch_state_coefficients[
                            direction - 1
                        ][index]
                        * directional_states[direction]
                    )
            branch_outputs.append(branch_output)
            new_branch_states.append(new_branch_state)
        branch_context = tf.reshape(
            tf.stack(branch_outputs, axis=1),
            (
                tf.shape(spin_context)[0],
                self.num_branches * self.branch_output_dim,
            ),
        )
        return branch_context, tf.stack(new_branch_states, axis=1)

    def call(
        self,
        spin_inputs,
        hidden_states,
        q_neighbours,
        training=False,
    ):
        spin_context = tf.concat(tuple(spin_inputs), axis=1)
        hidden_context = tf.concat(tuple(hidden_states), axis=1)
        branch_context, new_branch_states = self.branch_forward_spatial(
            spin_context,
            q_neighbours,
            training=training,
        )
        candidate_spin = tf.matmul(
            branch_context,
            self.candidate_spin_weight,
        )
        candidate_hidden = tf.matmul(
            hidden_context,
            self.candidate_hidden_kernel,
        )
        candidate = tf.tanh(
            candidate_spin + candidate_hidden + self.candidate_bias
        )
        update_spin = tf.matmul(branch_context, self.update_spin_weight)
        update_hidden = tf.matmul(hidden_context, self.update_hidden_kernel)
        update = tf.sigmoid(update_spin + update_hidden + self.update_bias)
        carried = tf.matmul(hidden_context, self.merge_kernel)
        hidden = update * candidate + (1.0 - update) * carried
        return hidden, new_branch_states


class SpatialQModulusNQS(PeriodicSineGRUNQS):
    """Periodic square NQS with spatial q routing and square-modulus output."""

    def __init__(
        self,
        lattice_size,
        q_mode,
        use_complex=True,
        h_symmetries=False,
        seed=101,
        kernel_initializer="glorot_uniform",
        tf_dtype=tf.float32,
        **kwargs,
    ):
        keras.Model.__init__(self, **kwargs)
        self.lattice_size = lattice_size
        self.num_spins = lattice_size * lattice_size
        self.Nx = lattice_size
        self.Ny = lattice_size
        self.N_spins = self.num_spins
        self.local_hilbert_space = LOCAL_SPIN_DIM
        self.use_complex = use_complex
        self.h_symmetries = h_symmetries
        self.tf_dtype = tf_dtype
        self.seed = seed
        self.q_mode = q_mode
        keras.utils.set_random_seed(seed)
        self.cell = SpatialQSineGRUCell(
            q_mode=q_mode,
            seed=seed,
            name="spatial_q_sine_gru_cell",
        )
        self.readout = keras.layers.Dense(
            LOCAL_SPIN_DIM,
            kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 500),
            bias_initializer="zeros",
            name="spin_readout",
        )
        if self.use_complex:
            self.dense_phase = keras.layers.Dense(
                LOCAL_SPIN_DIM,
                name="RNNWF_dense_phase",
                dtype=self.tf_dtype,
                kernel_initializer=kernel_initializer,
            )
        zero_spin_inputs = tuple(
            tf.zeros((1, LOCAL_SPIN_DIM), tf.float32)
            for _ in range(4)
        )
        zero_hidden_states = tuple(
            tf.zeros((1, HIDDEN_UNITS), tf.float32)
            for _ in range(4)
        )
        zero_q = tf.zeros(
            (1, NUM_BRANCHES, BRANCH_OUTPUT_DIM),
            tf.float32,
        )
        self.cell(
            zero_spin_inputs,
            zero_hidden_states,
            (zero_q, zero_q, zero_q, zero_q),
            training=False,
        )
        self.readout(tf.zeros((1, HIDDEN_UNITS), tf.float32))
        if self.use_complex:
            self.dense_phase(tf.zeros((1, HIDDEN_UNITS), self.tf_dtype))
        order = []
        for y in range(self.lattice_size):
            xs = (
                range(self.lattice_size)
                if y % 2 == 0
                else range(self.lattice_size - 1, -1, -1)
            )
            for x in xs:
                order.append(x * self.lattice_size + y)
        inverse = np.empty(self.num_spins, np.int32)
        inverse[np.asarray(order, np.int32)] = np.arange(
            self.num_spins,
            dtype=np.int32,
        )
        self.scan_indices = tf.constant(order, tf.int32)
        self.inverse_scan_indices = tf.constant(inverse, tf.int32)

    def modulus_probabilities(self, raw_outputs):
        squared = tf.square(raw_outputs)
        return squared / tf.reduce_sum(squared, axis=-1, keepdims=True)

    def _empty_q_context(self, batch_size):
        zero_q = tf.zeros(
            (batch_size, NUM_BRANCHES, BRANCH_OUTPUT_DIM),
            tf.float32,
        )
        q_states = {}
        for y in range(-2, self.lattice_size):
            for x in range(-2, self.lattice_size + 2):
                q_states[x, y] = zero_q
        return q_states

    def _neighbour_keys(self, x, y):
        horizontal_step = -1 if y % 2 == 0 else 1
        wrap_step = 1 if y % 2 == 0 else -1
        return (
            (x + horizontal_step, y),
            (x, y - 1),
            ((x + wrap_step) % self.lattice_size, y),
            (x, (y + 1) % self.lattice_size),
        )

    def _q_neighbours(self, x, y, q_states):
        return tuple(
            q_states[key]
            for key in self._neighbour_keys(x, y)
        )

    def call(self, spins, training=False):
        batch_size = tf.shape(spins)[0]
        spin_grid = tf.reshape(
            tf.cast(spins, tf.int32),
            (batch_size, self.lattice_size, self.lattice_size),
        )
        spin_inputs, hidden_states = self._empty_context(batch_size)
        q_states = self._empty_q_context(batch_size)
        raw_outputs = [None for _ in range(self.num_spins)]
        for y in range(self.lattice_size):
            for x in self._scan_x(y):
                neighbour_spins, neighbour_hidden = self._neighbours(
                    x,
                    y,
                    spin_inputs,
                    hidden_states,
                )
                hidden, new_q = self.cell(
                    neighbour_spins,
                    neighbour_hidden,
                    self._q_neighbours(x, y, q_states),
                    training=training,
                )
                hidden_states[x, y] = hidden
                q_states[x, y] = new_q
                raw_outputs[x * self.lattice_size + y] = self.readout(hidden)
                spin = spin_grid[:, x, y]
                spin_inputs[x, y] = tf.one_hot(
                    spin,
                    LOCAL_SPIN_DIM,
                    dtype=tf.float32,
                )
        return tf.stack(raw_outputs, axis=1)

    def sample(self, num_samples):
        spin_inputs, hidden_states = self._empty_context(num_samples)
        q_states = self._empty_q_context(num_samples)
        samples = [None for _ in range(self.num_spins)]
        num_up = tf.zeros((num_samples,), self.tf_dtype)
        num_generated_spins = 0
        for y in range(self.lattice_size):
            for x in self._scan_x(y):
                neighbour_spins, neighbour_hidden = self._neighbours(
                    x,
                    y,
                    spin_inputs,
                    hidden_states,
                )
                hidden, new_q = self.cell(
                    neighbour_spins,
                    neighbour_hidden,
                    self._q_neighbours(x, y, q_states),
                    training=False,
                )
                hidden_states[x, y] = hidden
                q_states[x, y] = new_q
                probabilities = self.modulus_probabilities(self.dense(hidden))
                if self.h_symmetries:
                    probabilities = self._mag_normalization(
                        probabilities,
                        num_up,
                        num_generated_spins,
                    )
                spin = tf.reshape(
                    tf.random.categorical(tf.math.log(probabilities), 1),
                    (-1,),
                )
                spin_inputs[x, y] = tf.one_hot(
                    spin,
                    self.local_hilbert_space,
                    dtype=self.tf_dtype,
                )
                samples[x * self.lattice_size + y] = tf.cast(
                    spin,
                    self.tf_dtype,
                )
                num_generated_spins += 1
                num_up += tf.cast(spin, self.tf_dtype)
        return tf.stack(samples, axis=1)

    def _raw_log_probsamps(self, samples):
        samples = tf.cast(samples, tf.int32)
        batch_size = tf.shape(samples)[0]
        spin_grid = tf.reshape(
            samples,
            (batch_size, self.lattice_size, self.lattice_size),
        )
        spin_inputs, hidden_states = self._empty_context(batch_size)
        q_states = self._empty_q_context(batch_size)
        log_probabilities = tf.zeros((batch_size,), self.tf_dtype)
        total_phases = tf.zeros((batch_size,), self.tf_dtype)
        num_up = tf.zeros((batch_size,), self.tf_dtype)
        num_generated_spins = 0
        for y in range(self.lattice_size):
            for x in self._scan_x(y):
                neighbour_spins, neighbour_hidden = self._neighbours(
                    x,
                    y,
                    spin_inputs,
                    hidden_states,
                )
                hidden, new_q = self.cell(
                    neighbour_spins,
                    neighbour_hidden,
                    self._q_neighbours(x, y, q_states),
                    training=False,
                )
                hidden_states[x, y] = hidden
                q_states[x, y] = new_q
                probabilities = self.modulus_probabilities(self.dense(hidden))
                if self.h_symmetries:
                    probabilities = self._mag_normalization(
                        probabilities,
                        num_up,
                        num_generated_spins,
                    )
                spin = spin_grid[:, x, y]
                log_probabilities += tf.math.log(
                    tf.gather(
                        probabilities,
                        spin,
                        axis=1,
                        batch_dims=1,
                    )
                )
                if self.use_complex:
                    total_phases += tf.gather(
                        self._phase_values(hidden),
                        spin,
                        axis=1,
                        batch_dims=1,
                    )
                spin_inputs[x, y] = tf.one_hot(
                    spin,
                    self.local_hilbert_space,
                    dtype=self.tf_dtype,
                )
                num_generated_spins += 1
                num_up += tf.cast(spin, self.tf_dtype)
        return log_probabilities, total_phases
