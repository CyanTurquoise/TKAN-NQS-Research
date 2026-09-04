"""Seven isolated autoregressive snake-TKAN NQS options."""

import random

import keras
import numpy as np
import tensorflow as tf

from experimental_tkan import ExperimentalTKANCell, SineKANLayer


_SPLINE_0_TO_4 = tuple(
    {"kind": "spline", "spline_order": order} for order in range(5)
)
_SINE_GRID_8 = tuple({"kind": "sine", "grid_size": 8} for _ in range(5))
_DEEP_SINE_4 = tuple(
    {
        "kind": "deep_sine",
        "grid_size": 8,
        "dimensions": (4, 4, 4, 4),
    }
    for _ in range(5)
)


OPTION_CONFIGS = {
    1: {
        "name": "corrected_spline_k5_a2_d2_independent_projections",
        "units": 128,
        "sub_kan_input_dim": 2,
        "sub_kan_output_dim": 2,
        "branch_specs": _SPLINE_0_TO_4,
        "independent_projection_initializers": True,
        "phase_head": "dense",
    },
    2: {
        "name": "spline_k5_a4_d8_shared_projection_initializer",
        "units": 128,
        "sub_kan_input_dim": 4,
        "sub_kan_output_dim": 8,
        "branch_specs": _SPLINE_0_TO_4,
        "independent_projection_initializers": False,
        "phase_head": "dense",
    },
    3: {
        "name": "spline_k5_a2_d2_sine_phase_head_g8",
        "units": 128,
        "sub_kan_input_dim": 2,
        "sub_kan_output_dim": 2,
        "branch_specs": _SPLINE_0_TO_4,
        "independent_projection_initializers": False,
        "phase_head": "sine",
    },
    4: {
        "name": "shallow_sine_k5_a2_d2_g8",
        "units": 128,
        "sub_kan_input_dim": 2,
        "sub_kan_output_dim": 2,
        "branch_specs": _SINE_GRID_8,
        "independent_projection_initializers": False,
        "phase_head": "dense",
    },
    5: {
        "name": "shallow_sine_k5_a4_d8_g8",
        "units": 128,
        "sub_kan_input_dim": 4,
        "sub_kan_output_dim": 8,
        "branch_specs": _SINE_GRID_8,
        "independent_projection_initializers": False,
        "phase_head": "dense",
    },
    6: {
        "name": "hybrid_k5_spline1_spline3_sine7_sine8_sine9_a4_d8",
        "units": 128,
        "sub_kan_input_dim": 4,
        "sub_kan_output_dim": 8,
        "branch_specs": (
            {"kind": "spline", "spline_order": 1},
            {"kind": "spline", "spline_order": 3},
            {"kind": "sine", "grid_size": 7},
            {"kind": "sine", "grid_size": 8},
            {"kind": "sine", "grid_size": 9},
        ),
        "independent_projection_initializers": False,
        "phase_head": "dense",
    },
    7: {
        "name": "deep_sine_k5_a4_d4_three_layers_g8",
        "units": 128,
        "sub_kan_input_dim": 4,
        "sub_kan_output_dim": 4,
        "branch_specs": _DEEP_SINE_4,
        "independent_projection_initializers": False,
        "phase_head": "dense",
    },
}

OPTION_IDS = tuple(
    f"option_{number:02d}_{suffix}"
    for number, suffix in (
        (1, "independent_init"),
        (2, "wide_spline"),
        (3, "sine_phase_head"),
        (4, "shallow_sine"),
        (5, "wide_sine"),
        (6, "hybrid"),
        (7, "deep_sine"),
    )
)


def _option_number(option_id):
    if isinstance(option_id, str):
        return OPTION_IDS.index(option_id) + 1
    return int(option_id)


class SnakeTKANOptionNQS(tf.Module):
    """One-dimensional snake TKAN with the parityAffect NQS interface."""

    def __init__(self, lattice_size, option_id, units=128, seed=101):
        option_number = _option_number(option_id)
        super().__init__(name=f"snake_tkan_option_{option_number:02d}")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)

        self.option_id = option_number
        self.option_config = OPTION_CONFIGS[self.option_id]
        self.units = units
        self.sub_kan_input_dim = self.option_config["sub_kan_input_dim"]
        self.sub_kan_output_dim = self.option_config["sub_kan_output_dim"]
        self.branch_specs = self.option_config["branch_specs"]
        self.cell = ExperimentalTKANCell(
            units=self.units,
            branch_specs=self.branch_specs,
            sub_kan_input_dim=self.sub_kan_input_dim,
            sub_kan_output_dim=self.sub_kan_output_dim,
            independent_projection_initializers=self.option_config[
                "independent_projection_initializers"
            ],
            seed=seed,
            name="experimental_tkan_cell",
        )
        self.probability_head = keras.layers.Dense(2, name="probability_head")
        if self.option_config["phase_head"] == "sine":
            self.phase_head = SineKANLayer(
                2,
                grid_size=8,
                is_first=True,
                amplitude_seed=seed + 1000,
                name="sine_phase_head",
            )
        else:
            self.phase_head = keras.layers.Dense(2, name="phase_head")

        zero_input = tf.zeros((1, 2), tf.float32)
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


ExperimentalSnakeTKANNQS = SnakeTKANOptionNQS


def option_config(option_id):
    return OPTION_CONFIGS[_option_number(option_id)]


def build_model(option_id, lattice_size=10, units=128, seed=101):
    return SnakeTKANOptionNQS(
        lattice_size=lattice_size,
        option_id=option_id,
        units=units,
        seed=seed,
    )
