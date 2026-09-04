"""Periodic Moss cell with parameter-matched Morlet Wav-KAN spin paths."""

import numpy as np
import keras
import tensorflow as tf


HIDDEN_UNITS = 64
BRANCH_INPUT_DIM = 4
BRANCH_OUTPUT_DIM = 8
NUM_WAVELETS = 3
MORLET_OMEGA0 = 5.0
NUM_BRANCHES = 5
LOCAL_SPIN_DIM = 2
SPIN_CONTEXT_DIM = 4 * LOCAL_SPIN_DIM


@keras.utils.register_keras_serializable(package="wav_gru")
class MorletWavKANLayer(keras.layers.Layer):
    """Parameter-matched A-to-D Morlet Wav-KAN transform."""

    def __init__(
        self,
        units=BRANCH_OUTPUT_DIM,
        num_wavelets=NUM_WAVELETS,
        omega0=MORLET_OMEGA0,
        seed=101,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.units = units
        self.num_wavelets = num_wavelets
        self.omega0 = omega0
        self.seed = seed

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        self.input_dim = input_dim
        parameter_shape = (self.units, input_dim, self.num_wavelets)
        self.log_scale = self.add_weight(
            name="log_scale",
            shape=parameter_shape,
            initializer="zeros",
            trainable=True,
        )
        self.translation = self.add_weight(
            name="translation",
            shape=parameter_shape,
            initializer="zeros",
            trainable=True,
        )
        weight_bound = 1.0 / np.sqrt(input_dim * self.num_wavelets)
        self.wavelet_weight = self.add_weight(
            name="wavelet_weight",
            shape=parameter_shape,
            initializer=keras.initializers.RandomUniform(
                minval=-weight_bound,
                maxval=weight_bound,
                seed=self.seed,
            ),
            trainable=True,
        )
        self.bias = self.add_weight(
            name="bias",
            shape=(self.units,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs, training=False):
        del training
        scale = tf.exp(self.log_scale) + keras.backend.epsilon()
        standardized = (
            inputs[:, None, :, None] - self.translation[None, :, :, :]
        ) / scale[None, :, :, :]
        wavelet = tf.cos(self.omega0 * standardized) * tf.exp(
            -0.5 * tf.square(standardized)
        )
        return (
            tf.reduce_sum(
                wavelet * self.wavelet_weight[None, :, :, :],
                axis=(2, 3),
            )
            + self.bias[None, :]
        )


@keras.utils.register_keras_serializable(package="wav_gru")
class WavGRUCell(keras.layers.Layer):
    """Moss periodic update with two Morlet Wav-KAN spin paths."""

    def __init__(self, seed=101, **kwargs):
        super().__init__(**kwargs)
        self.units = HIDDEN_UNITS
        self.num_branches = NUM_BRANCHES
        self.branch_input_dim = BRANCH_INPUT_DIM
        self.branch_output_dim = BRANCH_OUTPUT_DIM
        self.num_wavelets = NUM_WAVELETS
        self.omega0 = MORLET_OMEGA0
        self.seed = seed
        self.branches = [
            MorletWavKANLayer(
                seed=seed + 100 + index,
                name=f"morlet_wav_branch_{index}",
            )
            for index in range(self.num_branches)
        ]
        for index, branch in enumerate(self.branches):
            setattr(self, f"branch_{index}", branch)

    def build(self, input_shape):
        hidden_context_dim = 4 * self.units
        branch_context_dim = self.num_branches * self.branch_output_dim
        self.candidate_hidden_kernel = self.add_weight(
            name="candidate_hidden_kernel",
            shape=(hidden_context_dim, self.units),
            initializer=keras.initializers.VarianceScaling(
                scale=1.0, mode="fan_avg", distribution="uniform", seed=self.seed + 1
            ),
        )
        self.update_hidden_kernel = self.add_weight(
            name="update_hidden_kernel",
            shape=(hidden_context_dim, self.units),
            initializer=keras.initializers.VarianceScaling(
                scale=1.0, mode="fan_avg", distribution="uniform", seed=self.seed + 2
            ),
        )
        self.candidate_bias = self.add_weight(
            name="candidate_bias",
            shape=(self.units,),
            initializer=keras.initializers.VarianceScaling(
                scale=1.0, mode="fan_avg", distribution="uniform", seed=self.seed + 3
            ),
        )
        self.update_bias = self.add_weight(
            name="update_bias",
            shape=(self.units,),
            initializer=keras.initializers.VarianceScaling(
                scale=1.0, mode="fan_avg", distribution="uniform", seed=self.seed + 4
            ),
        )
        self.merge_kernel = self.add_weight(
            name="merge_kernel",
            shape=(hidden_context_dim, self.units),
            initializer=keras.initializers.VarianceScaling(
                scale=1.0, mode="fan_avg", distribution="uniform", seed=self.seed + 5
            ),
        )
        self.branch_spin_kernel = self.add_weight(
            name="branch_spin_kernel",
            shape=(self.num_branches, SPIN_CONTEXT_DIM, self.branch_input_dim),
            initializer=keras.initializers.GlorotUniform(seed=self.seed + 6),
        )
        self.branch_state_kernel = self.add_weight(
            name="branch_state_kernel",
            shape=(self.num_branches, self.branch_output_dim, self.branch_input_dim),
            initializer=keras.initializers.GlorotUniform(seed=self.seed + 7),
        )
        self.branch_state_coefficients = self.add_weight(
            name="branch_state_coefficients",
            shape=(self.num_branches, 2 * self.branch_output_dim),
            initializer=keras.initializers.GlorotUniform(seed=self.seed + 8),
        )
        self.candidate_spin_weight = self.add_weight(
            name="candidate_spin_weight",
            shape=(branch_context_dim, self.units),
            initializer=keras.initializers.GlorotUniform(seed=self.seed + 9),
        )
        self.update_spin_weight = self.add_weight(
            name="update_spin_weight",
            shape=(branch_context_dim, self.units),
            initializer=keras.initializers.GlorotUniform(seed=self.seed + 10),
        )
        for branch in self.branches:
            branch.build((None, self.branch_input_dim))
        super().build(input_shape)

    def initial_branch_states(self, batch_size):
        return [
            tf.zeros((batch_size, self.branch_output_dim), tf.float32)
            for _ in range(self.num_branches)
        ]

    def branch_forward(self, spin_context, branch_states, training=False):
        branch_outputs = []
        new_branch_states = []
        for index, (branch, branch_state) in enumerate(
            zip(self.branches, branch_states)
        ):
            branch_input = tf.matmul(spin_context, self.branch_spin_kernel[index])
            branch_input += tf.matmul(branch_state, self.branch_state_kernel[index])
            branch_output = branch(branch_input, training=training)
            output_coefficient, state_coefficient = tf.split(
                self.branch_state_coefficients[index], 2, axis=0
            )
            new_branch_state = (
                output_coefficient * branch_output
                + state_coefficient * branch_state
            )
            branch_outputs.append(branch_output)
            new_branch_states.append(new_branch_state)
        branch_context = tf.reshape(
            tf.transpose(tf.stack(branch_outputs, axis=0), perm=(1, 0, 2)),
            (tf.shape(spin_context)[0], self.num_branches * self.branch_output_dim),
        )
        return branch_context, new_branch_states

    def call(self, spin_inputs, hidden_states, branch_states, training=False):
        spin_context = tf.concat(tuple(spin_inputs), axis=1)
        hidden_context = tf.concat(tuple(hidden_states), axis=1)
        branch_context, new_branch_states = self.branch_forward(
            spin_context, branch_states, training=training
        )
        candidate_spin = tf.matmul(branch_context, self.candidate_spin_weight)
        candidate_hidden = tf.matmul(hidden_context, self.candidate_hidden_kernel)
        candidate = tf.tanh(candidate_spin + candidate_hidden + self.candidate_bias)
        update_spin = tf.matmul(branch_context, self.update_spin_weight)
        update_hidden = tf.matmul(hidden_context, self.update_hidden_kernel)
        update = tf.sigmoid(update_spin + update_hidden + self.update_bias)
        carried = tf.matmul(hidden_context, self.merge_kernel)
        hidden = update * candidate + (1.0 - update) * carried
        return hidden, new_branch_states


@keras.utils.register_keras_serializable(package="wav_gru")
class PeriodicWavGRU(keras.Model):
    """Configuration-to-logits periodic square-lattice WavGRU model."""

    def __init__(self, lattice_size, seed=101, **kwargs):
        super().__init__(**kwargs)
        self.lattice_size = lattice_size
        self.num_spins = lattice_size * lattice_size
        self.seed = seed
        keras.utils.set_random_seed(seed)
        self.cell = WavGRUCell(seed=seed, name="wav_gru_cell")
        self.readout = keras.layers.Dense(
            LOCAL_SPIN_DIM,
            kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 500),
            bias_initializer="zeros",
            name="spin_readout",
        )
        zero_spin_inputs = tuple(
            tf.zeros((1, LOCAL_SPIN_DIM), tf.float32) for _ in range(4)
        )
        zero_hidden_states = tuple(
            tf.zeros((1, HIDDEN_UNITS), tf.float32) for _ in range(4)
        )
        self.cell(
            zero_spin_inputs,
            zero_hidden_states,
            self.cell.initial_branch_states(1),
            training=False,
        )
        self.readout(tf.zeros((1, HIDDEN_UNITS), tf.float32))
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
            self.num_spins, dtype=np.int32
        )
        self.scan_indices = tf.constant(order, tf.int32)
        self.inverse_scan_indices = tf.constant(inverse, tf.int32)

    @property
    def parameter_count(self):
        return sum(int(np.prod(variable.shape)) for variable in self.trainable_variables)

    def _empty_context(self, batch_size):
        zero_spin = tf.zeros((batch_size, LOCAL_SPIN_DIM), tf.float32)
        zero_hidden = tf.zeros((batch_size, HIDDEN_UNITS), tf.float32)
        spin_inputs = {}
        hidden_states = {}
        for y in range(-2, self.lattice_size):
            for x in range(-2, self.lattice_size + 2):
                spin_inputs[x, y] = zero_spin
                hidden_states[x, y] = zero_hidden
        return spin_inputs, hidden_states

    def _scan_x(self, y):
        if y % 2 == 0:
            return range(self.lattice_size)
        return range(self.lattice_size - 1, -1, -1)

    def _neighbours(self, x, y, spin_inputs, hidden_states):
        horizontal_step = -1 if y % 2 == 0 else 1
        wrap_step = 1 if y % 2 == 0 else -1
        keys = (
            (x + horizontal_step, y),
            (x, y - 1),
            ((x + wrap_step) % self.lattice_size, y),
            (x, (y + 1) % self.lattice_size),
        )
        return (
            tuple(spin_inputs[key] for key in keys),
            tuple(hidden_states[key] for key in keys),
        )

    def call(self, spins, training=False):
        batch_size = tf.shape(spins)[0]
        spin_grid = tf.reshape(
            tf.cast(spins, tf.int32),
            (batch_size, self.lattice_size, self.lattice_size),
        )
        spin_inputs, hidden_states = self._empty_context(batch_size)
        branch_states = self.cell.initial_branch_states(batch_size)
        logits = [None for _ in range(self.num_spins)]
        for y in range(self.lattice_size):
            for x in self._scan_x(y):
                neighbour_spins, neighbour_hidden = self._neighbours(
                    x, y, spin_inputs, hidden_states
                )
                hidden, branch_states = self.cell(
                    neighbour_spins,
                    neighbour_hidden,
                    branch_states,
                    training=training,
                )
                hidden_states[x, y] = hidden
                logits[x * self.lattice_size + y] = self.readout(hidden)
                spin = spin_grid[:, x, y]
                spin_inputs[x, y] = tf.one_hot(
                    spin, LOCAL_SPIN_DIM, dtype=tf.float32
                )
        return tf.stack(logits, axis=1)

    def sample(self, num_samples):
        spin_inputs, hidden_states = self._empty_context(num_samples)
        branch_states = self.cell.initial_branch_states(num_samples)
        samples = [None for _ in range(self.num_spins)]
        for y in range(self.lattice_size):
            for x in self._scan_x(y):
                neighbour_spins, neighbour_hidden = self._neighbours(
                    x, y, spin_inputs, hidden_states
                )
                hidden, branch_states = self.cell(
                    neighbour_spins,
                    neighbour_hidden,
                    branch_states,
                    training=False,
                )
                hidden_states[x, y] = hidden
                spin = tf.reshape(
                    tf.random.categorical(self.readout(hidden), 1),
                    (-1,),
                )
                spin_inputs[x, y] = tf.one_hot(
                    spin, LOCAL_SPIN_DIM, dtype=tf.float32
                )
                samples[x * self.lattice_size + y] = tf.cast(spin, tf.float32)
        return tf.stack(samples, axis=1)

    def log_probsamps(self, samples):
        spin_indices = tf.cast(samples, tf.int32)
        log_conditionals = tf.nn.log_softmax(self(samples), axis=2)
        selected_log_conditionals = tf.gather(
            log_conditionals,
            spin_indices,
            axis=2,
            batch_dims=2,
        )
        log_probabilities = tf.reduce_sum(selected_log_conditionals, axis=1)
        log_amplitudes = tf.complex(
            0.5 * log_probabilities,
            tf.zeros_like(log_probabilities),
        )
        return log_probabilities, log_amplitudes
