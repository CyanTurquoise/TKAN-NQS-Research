"""Option-5 snake TKAN_NQS conditioned on the current site's position."""

import random
import importlib.util
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
SOURCE_EXPERIMENT = (
    PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
)
CELL_SPEC = importlib.util.spec_from_file_location(
    "position_xy_source_experimental_tkan",
    SOURCE_EXPERIMENT / "experimental_tkan.py",
)
CELL_MODULE = importlib.util.module_from_spec(CELL_SPEC)
CELL_SPEC.loader.exec_module(CELL_MODULE)
ExperimentalTKANCell = CELL_MODULE.ExperimentalTKANCell


BRANCH_SPECS = tuple({"kind": "sine", "grid_size": 8} for _ in range(5))

MODEL_CONFIG = {
    "name": "shallow_sine_k5_a4_d8_g8_position_xy",
    "units": 128,
    "sub_kan_input_dim": 4,
    "sub_kan_output_dim": 8,
    "branch_specs": BRANCH_SPECS,
    "independent_projection_initializers": False,
    "phase_head": "dense",
    "cell_input_dim": 4,
    "cell_input_fields": (
        "previous_spin_one_hot_0",
        "previous_spin_one_hot_1",
        "current_site_x_normalized",
        "current_site_y_normalized",
    ),
    "position_encoding": "absolute_xy_linearly_normalized_to_minus1_plus1",
}


class PositionSnakeTKANNQS(tf.Module):
    """Wide shallow-Sine snake TKAN with deterministic current-site XY input."""

    def __init__(self, lattice_size, units=128, seed=101):
        super().__init__(name="snake_tkan_option_05_position_xy")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)

        self.units = units
        self.sub_kan_input_dim = 4
        self.sub_kan_output_dim = 8
        self.branch_specs = BRANCH_SPECS
        self.cell = ExperimentalTKANCell(
            units=self.units,
            branch_specs=self.branch_specs,
            sub_kan_input_dim=self.sub_kan_input_dim,
            sub_kan_output_dim=self.sub_kan_output_dim,
            independent_projection_initializers=False,
            seed=seed,
            name="experimental_tkan_cell",
        )
        self.probability_head = keras.layers.Dense(2, name="probability_head")
        self.phase_head = keras.layers.Dense(2, name="phase_head")

        zero_input = tf.zeros((1, 4), tf.float32)
        self.cell(zero_input, self._zero_states(1), training=False)
        self.probability_head(tf.zeros((1, self.units), tf.float32))
        self.phase_head(tf.zeros((1, self.units), tf.float32))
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

    def set_lattice(self, lattice_size):
        self.L = lattice_size
        self.num_spins = lattice_size * lattice_size
        order = []
        positions = []
        for y in range(lattice_size):
            xs = (
                range(lattice_size)
                if y % 2 == 0
                else range(lattice_size - 1, -1, -1)
            )
            for x in xs:
                order.append(x * lattice_size + y)
                positions.append(
                    (
                        2.0 * x / (lattice_size - 1) - 1.0,
                        2.0 * y / (lattice_size - 1) - 1.0,
                    )
                )

        inverse = np.empty(self.num_spins, np.int32)
        inverse[np.asarray(order, np.int32)] = np.arange(
            self.num_spins, dtype=np.int32
        )
        self.scan_indices = tf.constant(order, tf.int32)
        self.inverse_scan_indices = tf.constant(inverse, tf.int32)
        self.scan_positions = tf.constant(positions, tf.float32)

    def _zero_states(self, batch_size):
        return self.cell.get_initial_state(batch_size, dtype=tf.float32)

    def _cell_input(self, previous_spin, index):
        position = self.scan_positions[index][tf.newaxis, :]
        position = tf.broadcast_to(position, tf.shape(previous_spin))
        return tf.concat((previous_spin, position), axis=1)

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
            cell_input = self._cell_input(previous_spin, index)
            hidden, states = self.cell(cell_input, states, training=False)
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
            cell_input = self._cell_input(previous_spin, index)
            hidden, states = self.cell(cell_input, states, training=False)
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


def model_config(units=128):
    return {**MODEL_CONFIG, "units": units}
