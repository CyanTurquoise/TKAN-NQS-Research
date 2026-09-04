"""SineGRU workflow with each SineKAN transform replaced by a matched MLP."""

import numpy as np
import keras
import tensorflow as tf

from SineGRU.model import (
    BRANCH_INPUT_DIM,
    BRANCH_OUTPUT_DIM,
    GRID_SIZE,
    HIDDEN_UNITS,
    LOCAL_SPIN_DIM,
    NUM_BRANCHES,
    PeriodicSineGRU,
    SineGRUCell,
)


MLP_HIDDEN_UNITS = 24


@keras.utils.register_keras_serializable(package="sine_gru_mlp")
class MLPBranch(keras.layers.Layer):
    """Parameter-matched traditional MLP with the same [B,4] -> [B,8] contract."""

    def __init__(
        self,
        units=BRANCH_OUTPUT_DIM,
        hidden_units=MLP_HIDDEN_UNITS,
        seed=101,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.units = units
        self.hidden_units = hidden_units
        self.seed = seed

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        self.hidden = keras.layers.Dense(
            self.hidden_units,
            activation="tanh",
            use_bias=False,
            kernel_initializer=keras.initializers.LecunNormal(seed=self.seed),
            name="hidden",
        )
        self.output_layer = keras.layers.Dense(
            self.units,
            activation=None,
            use_bias=True,
            kernel_initializer=keras.initializers.LecunNormal(seed=self.seed + 1_000),
            bias_initializer="zeros",
            name="output",
        )
        self.hidden.build((None, input_dim))
        self.output_layer.build((None, self.hidden_units))
        super().build(input_shape)

    def call(self, inputs, training=False):
        return self.output_layer(self.hidden(inputs, training=training), training=training)


@keras.utils.register_keras_serializable(package="sine_gru_mlp")
class MLPGRUCell(SineGRUCell):
    """The original SineGRU cell with only its five basis layers replaced."""

    def __init__(self, seed=101, **kwargs):
        keras.layers.Layer.__init__(self, **kwargs)
        self.units = HIDDEN_UNITS
        self.num_branches = NUM_BRANCHES
        self.branch_input_dim = BRANCH_INPUT_DIM
        self.branch_output_dim = BRANCH_OUTPUT_DIM
        self.grid_size = GRID_SIZE
        self.seed = seed
        self.branches = [
            MLPBranch(seed=seed + 100 + index, name=f"mlp_branch_{index}")
            for index in range(self.num_branches)
        ]
        for index, branch in enumerate(self.branches):
            setattr(self, f"branch_{index}", branch)


@keras.utils.register_keras_serializable(package="sine_gru_mlp")
class PeriodicMLPGRU(PeriodicSineGRU):
    """Periodic SineGRU dataflow using five MLP basis branches."""

    def __init__(self, lattice_size, seed=101, **kwargs):
        keras.Model.__init__(self, **kwargs)
        self.lattice_size = lattice_size
        self.num_spins = lattice_size * lattice_size
        self.seed = seed
        keras.utils.set_random_seed(seed)
        self.cell = MLPGRUCell(seed=seed, name="sine_gru_cell")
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
            self.num_spins,
            dtype=np.int32,
        )
        self.scan_indices = tf.constant(order, tf.int32)
        self.inverse_scan_indices = tf.constant(inverse, tf.int32)
