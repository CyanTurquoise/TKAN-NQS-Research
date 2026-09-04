"""Unconstrained complex periodic RNN with a three-channel parity adapter."""

import random

import numpy as np
import tensorflow as tf


ARM_MASKS = {
    "baseline": None,
    "zero": (0.0, 0.0, 0.0),
    "neel": (1.0, 0.0, 0.0),
    "stripe": (0.0, 1.0, 1.0),
}


class MDPeriodic(tf.keras.layers.SimpleRNNCell):
    """The periodic four-neighbour recurrent cell from the PRB baseline."""

    def __init__(self, units, local_hilbert_size=2, dtype=tf.float32):
        super().__init__(units=units, name="RNN")
        self.input_size = local_hilbert_size
        self.cell_dtype = dtype
        self.kernel_initializer = tf.keras.initializers.VarianceScaling(
            scale=1.0,
            mode="fan_avg",
            distribution="uniform",
        )

    def build(self, input_shape):
        self.W = self.add_weight(
            name="W_RNN",
            shape=(4 * (self.units + self.input_size), self.units),
            initializer=self.kernel_initializer,
            dtype=self.cell_dtype,
        )
        self.b = self.add_weight(
            name="b_RNN",
            shape=(self.units,),
            initializer=self.kernel_initializer,
            dtype=self.cell_dtype,
        )
        self.Wg = self.add_weight(
            name="Wg_RNN",
            shape=(4 * (self.units + self.input_size), self.units),
            initializer=self.kernel_initializer,
            dtype=self.cell_dtype,
        )
        self.bg = self.add_weight(
            name="bg_RNN",
            shape=(self.units,),
            initializer=self.kernel_initializer,
            dtype=self.cell_dtype,
        )
        self.Wmerge = self.add_weight(
            name="Wmerge_RNN",
            shape=(4 * self.units, self.units),
            initializer=self.kernel_initializer,
            dtype=self.cell_dtype,
        )

    def call(self, inputs, states, training=False):
        merged = tf.concat((*inputs, *states), axis=1)
        candidate = tf.nn.tanh(tf.matmul(merged, self.W) + self.b)
        update = tf.nn.sigmoid(tf.matmul(merged, self.Wg) + self.bg)
        carried = tf.matmul(tf.concat(states, axis=1), self.Wmerge)
        new_state = update * candidate + (1.0 - update) * carried
        return new_state, new_state


class PhysicsAdapter(tf.keras.layers.Layer):
    """Shared residual adapter used by the zero, Neel, and stripe arms."""

    def __init__(self, units=128, hidden_units=139, residual_init=1e-3):
        super().__init__(name="physics_adapter", dtype=tf.float32)
        self.net = tf.keras.Sequential(
            (
                tf.keras.layers.Dense(hidden_units, activation="tanh"),
                tf.keras.layers.Dense(units),
            ),
            name="adapter_net",
        )
        self.residual_scale = self.add_weight(
            name="residual_scale",
            shape=(),
            initializer=tf.keras.initializers.Constant(residual_init),
            trainable=True,
        )

    def call(self, hidden, features):
        delta = self.net(tf.concat((hidden, features), axis=1))
        return hidden + self.residual_scale * delta


class PeriodicRNN(tf.Module):
    """Complex periodic autoregressive wavefunction without imposed symmetries."""

    def __init__(
        self,
        lattice_size,
        arm="baseline",
        units=128,
        adapter_hidden=139,
        residual_init=1e-3,
        seed=101,
    ):
        super().__init__(name=f"periodic_rnn_{arm}")
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)

        self.arm = arm
        self.units = units
        self.feature_mask = ARM_MASKS[arm]
        self.rnn = MDPeriodic(units)
        self.readout = tf.keras.layers.Dense(2, name="RNNWF_dense")
        self.phase_readout = tf.keras.layers.Dense(2, name="RNNWF_dense_phase")
        self.adapter = None
        if self.feature_mask is not None:
            self.adapter = PhysicsAdapter(units, adapter_hidden, residual_init)

        zero_inputs = tuple(tf.zeros((1, 2), tf.float32) for _ in range(4))
        zero_states = tuple(tf.zeros((1, units), tf.float32) for _ in range(4))
        self.rnn(zero_inputs, zero_states)
        self.readout(tf.zeros((1, units), tf.float32))
        self.phase_readout(tf.zeros((1, units), tf.float32))
        if self.adapter is not None:
            self.adapter(tf.zeros((1, units), tf.float32), tf.zeros((1, 3), tf.float32))

        self.set_lattice(lattice_size)

    @property
    def trainable_variables(self):
        variables = (
            list(self.rnn.trainable_variables)
            + list(self.readout.trainable_variables)
            + list(self.phase_readout.trainable_variables)
        )
        if self.adapter is not None:
            variables += list(self.adapter.trainable_variables)
        return variables

    @property
    def parameter_count(self):
        return sum(int(np.prod(variable.shape)) for variable in self.trainable_variables)

    def set_lattice(self, lattice_size):
        self.L = lattice_size
        self.num_spins = lattice_size * lattice_size

    def physics_features(self, x, y, batch_size):
        raw = tf.constant(
            (
                1.0 if (x + y) % 2 == 0 else -1.0,
                1.0 if x % 2 == 0 else -1.0,
                1.0 if y % 2 == 0 else -1.0,
            ),
            tf.float32,
        )
        masked = raw * tf.constant(self.feature_mask, tf.float32)
        return tf.broadcast_to(masked[tf.newaxis, :], (batch_size, 3))

    def _empty_scan(self, batch_size):
        zero_input = tf.zeros((batch_size, 2), tf.float32)
        zero_state = tf.zeros((batch_size, self.units), tf.float32)
        inputs = {}
        states = {}
        for y in range(-2, self.L):
            for x in range(-2, self.L + 2):
                inputs[x, y] = zero_input
                states[x, y] = zero_state
        return inputs, states

    def _scan_x(self, y):
        if y % 2 == 0:
            return range(self.L)
        return range(self.L - 1, -1, -1)

    def _neighbours(self, x, y, inputs, states):
        horizontal_step = -1 if y % 2 == 0 else 1
        wrap_step = 1 if y % 2 == 0 else -1
        keys = (
            (x + horizontal_step, y),
            (x, y - 1),
            ((x + wrap_step) % self.L, y),
            (x, (y + 1) % self.L),
        )
        return tuple(inputs[key] for key in keys), tuple(states[key] for key in keys)

    def _site_hidden(self, x, y, inputs, states):
        neighbour_inputs, neighbour_states = self._neighbours(x, y, inputs, states)
        hidden, _ = self.rnn(neighbour_inputs, neighbour_states)
        if self.adapter is not None:
            features = self.physics_features(x, y, tf.shape(hidden)[0])
            hidden = self.adapter(hidden, features)
        states[x, y] = hidden
        return hidden

    def _site_probabilities(self, hidden):
        probabilities = tf.nn.softmax(self.readout(hidden), axis=1)
        return tf.clip_by_value(probabilities, 1e-10, 1.0)

    def _site_phases(self, hidden):
        return tf.constant(np.pi, tf.float32) * tf.nn.softsign(
            self.phase_readout(hidden)
        )

    def sample(self, num_samples):
        inputs, states = self._empty_scan(num_samples)
        samples = [[None for _ in range(self.L)] for _ in range(self.L)]

        for y in range(self.L):
            for x in self._scan_x(y):
                hidden = self._site_hidden(x, y, inputs, states)
                probabilities = self._site_probabilities(hidden)
                spin = tf.reshape(
                    tf.random.categorical(tf.math.log(probabilities), 1),
                    (-1,),
                )
                inputs[x, y] = tf.one_hot(spin, 2, dtype=tf.float32)
                samples[x][y] = tf.cast(spin, tf.float32)

        grid = tf.stack(
            [tf.stack(samples[x], axis=1) for x in range(self.L)],
            axis=1,
        )
        return tf.reshape(grid, (num_samples, self.num_spins))

    def _raw_log_amplitudes(self, samples):
        batch_size = tf.shape(samples)[0]
        sample_grid = tf.reshape(tf.cast(samples, tf.int32), (batch_size, self.L, self.L))
        inputs, states = self._empty_scan(batch_size)
        log_probabilities = tf.zeros((batch_size,), tf.float32)
        total_phases = tf.zeros((batch_size,), tf.float32)

        for y in range(self.L):
            for x in self._scan_x(y):
                hidden = self._site_hidden(x, y, inputs, states)
                probabilities = self._site_probabilities(hidden)
                phases = self._site_phases(hidden)
                spin = sample_grid[:, x, y]
                inputs[x, y] = tf.one_hot(spin, 2, dtype=tf.float32)
                log_probabilities += tf.math.log(
                    tf.gather(probabilities, spin, batch_dims=1)
                )
                total_phases += tf.gather(phases, spin, batch_dims=1)
        return log_probabilities, total_phases

    def log_probsamps(self, samples):
        log_probabilities, total_phases = self._raw_log_amplitudes(samples)
        return log_probabilities, tf.complex(
            0.5 * log_probabilities,
            total_phases,
        )
