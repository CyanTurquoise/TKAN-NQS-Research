"""Complex autoregressive NQS driven by the unchanged one-branch TKAN cell."""

import random

import keras
import numpy as np
import tensorflow as tf
from tkan.tkan import TKANCell


class SnakeTKANNQS(tf.Module):
    """One-dimensional snake TKAN with the parityAffect NQS interface."""

    def __init__(
        self,
        lattice_size,
        units=128,
        sub_kan_input_dim=2,
        sub_kan_output_dim=2,
        seed=101,
    ):
        super().__init__(name="snake_tkan_nqs")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)

        self.units = units
        self.sub_kan_input_dim = sub_kan_input_dim
        self.sub_kan_output_dim = sub_kan_output_dim
        self.cell = TKANCell(
            units,
            sub_kan_configs=[None],
            sub_kan_input_dim=sub_kan_input_dim,
            sub_kan_output_dim=sub_kan_output_dim,
            dropout=0.0,
            recurrent_dropout=0.0,
            seed=seed,
            name="tkan_cell",
        )
        self.readout = keras.layers.Dense(2, name="RNNWF_dense")
        self.phase_readout = keras.layers.Dense(2, name="RNNWF_dense_phase")

        zero_input = tf.zeros((1, 2), tf.float32)
        zero_states = self._zero_states(1)
        self.cell(zero_input, zero_states, training=False)
        self.kan_branch = self.cell.tkan_sub_layers[0]
        self.readout(tf.zeros((1, units), tf.float32))
        self.phase_readout(tf.zeros((1, units), tf.float32))
        self.set_lattice(lattice_size)

    @property
    def trainable_variables(self):
        return (
            list(self.cell.trainable_variables)
            + list(self.readout.trainable_variables)
            + list(self.phase_readout.trainable_variables)
        )

    @property
    def parameter_count(self):
        return sum(int(np.prod(variable.shape)) for variable in self.trainable_variables)

    def set_lattice(self, lattice_size):
        self.L = lattice_size
        self.num_spins = lattice_size * lattice_size
        order = []
        for y in range(lattice_size):
            xs = range(lattice_size) if y % 2 == 0 else range(lattice_size - 1, -1, -1)
            for x in xs:
                order.append(x * lattice_size + y)
        inverse = np.empty(self.num_spins, np.int32)
        inverse[np.asarray(order, np.int32)] = np.arange(self.num_spins, dtype=np.int32)
        self.scan_indices = tf.constant(order, tf.int32)
        self.inverse_scan_indices = tf.constant(inverse, tf.int32)

    def _zero_states(self, batch_size):
        return [
            tf.zeros((batch_size, self.units), tf.float32),
            tf.zeros((batch_size, self.units), tf.float32),
            tf.zeros((batch_size, self.sub_kan_output_dim), tf.float32),
        ]

    def _site_probabilities(self, hidden):
        probabilities = tf.nn.softmax(self.readout(hidden), axis=1)
        return tf.clip_by_value(probabilities, 1e-10, 1.0)

    def _site_phases(self, hidden):
        return tf.constant(np.pi, tf.float32) * tf.nn.softsign(
            self.phase_readout(hidden)
        )

    def sample(self, num_samples):
        previous_spin = tf.zeros((num_samples, 2), tf.float32)
        hidden, cell_state, branch_state = self._zero_states(num_samples)
        sampled = tf.TensorArray(tf.float32, size=self.num_spins)

        def body(index, previous_spin, hidden, cell_state, branch_state, sampled):
            hidden, new_states = self.cell(
                previous_spin,
                [hidden, cell_state, branch_state],
                training=False,
            )
            probabilities = self._site_probabilities(hidden)
            spin = tf.reshape(
                tf.random.categorical(tf.math.log(probabilities), 1),
                (-1,),
            )
            previous_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            sampled = sampled.write(index, tf.cast(spin, tf.float32))
            return (
                index + 1,
                previous_spin,
                new_states[0],
                new_states[1],
                new_states[2],
                sampled,
            )

        _, _, _, _, _, sampled = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (
                tf.constant(0),
                previous_spin,
                hidden,
                cell_state,
                branch_state,
                sampled,
            ),
        )
        snake_samples = tf.transpose(sampled.stack(), (1, 0))
        return tf.gather(snake_samples, self.inverse_scan_indices, axis=1)

    def _raw_log_amplitudes(self, samples):
        samples = tf.cast(samples, tf.int32)
        snake_samples = tf.gather(samples, self.scan_indices, axis=1)
        batch_size = tf.shape(samples)[0]
        previous_spin = tf.zeros((batch_size, 2), tf.float32)
        hidden, cell_state, branch_state = self._zero_states(batch_size)
        log_probabilities = tf.zeros((batch_size,), tf.float32)
        total_phases = tf.zeros((batch_size,), tf.float32)

        def body(
            index,
            previous_spin,
            hidden,
            cell_state,
            branch_state,
            log_probabilities,
            total_phases,
        ):
            hidden, new_states = self.cell(
                previous_spin,
                [hidden, cell_state, branch_state],
                training=False,
            )
            probabilities = self._site_probabilities(hidden)
            phases = self._site_phases(hidden)
            spin = snake_samples[:, index]
            log_probabilities += tf.math.log(
                tf.gather(probabilities, spin, batch_dims=1)
            )
            total_phases += tf.gather(phases, spin, batch_dims=1)
            previous_spin = tf.one_hot(spin, 2, dtype=tf.float32)
            return (
                index + 1,
                previous_spin,
                new_states[0],
                new_states[1],
                new_states[2],
                log_probabilities,
                total_phases,
            )

        _, _, _, _, _, log_probabilities, total_phases = tf.while_loop(
            lambda index, *_: index < self.num_spins,
            body,
            (
                tf.constant(0),
                previous_spin,
                hidden,
                cell_state,
                branch_state,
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
