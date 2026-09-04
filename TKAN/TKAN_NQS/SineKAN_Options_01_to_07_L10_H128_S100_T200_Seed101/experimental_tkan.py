"""Configurable direct-cell TKAN components for the seven isolated options."""

import numpy as np
import keras
import tensorflow as tf
from keras_efficient_kan import KANLinear


@keras.utils.register_keras_serializable(
    package="snake_tkan_options", name="SineKANLayer"
)
class SineKANLayer(keras.layers.Layer):
    """Paper-faithful SineKAN edge-function layer."""

    def __init__(
        self,
        units,
        grid_size=8,
        is_first=False,
        add_bias=True,
        amplitude_seed=101,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.units = units
        self.grid_size = grid_size
        self.is_first = is_first
        self.add_bias = add_bias
        self.amplitude_seed = amplitude_seed

    def build(self, input_shape):
        self.input_dim = int(input_shape[-1])

        grid_phase = np.linspace(0.0, np.pi, self.grid_size, dtype=np.float32)[
            None, :
        ]
        input_phase = np.linspace(0.0, np.pi, self.input_dim, dtype=np.float32)[
            :, None
        ]
        grid_phase_rng = np.random.default_rng(42)
        input_phase_rng = np.random.default_rng(42)
        grid_perturbation = (
            grid_phase_rng.uniform(size=(1, self.grid_size)).astype(np.float32)
            * (0.1 / self.grid_size)
        )
        input_perturbation = (
            input_phase_rng.uniform(size=(self.input_dim, 1)).astype(np.float32)
            * (0.1 / self.input_dim)
        )
        phase = grid_phase + input_phase + grid_perturbation + input_perturbation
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
        self.amplitudes = keras.layers.Dense(
            self.units,
            use_bias=self.add_bias,
            kernel_initializer=keras.initializers.LecunNormal(
                seed=self.amplitude_seed
            ),
            bias_initializer="zeros",
            name="amplitudes",
        )
        self.amplitudes.build((None, self.input_dim * self.grid_size))
        super().build(input_shape)

    def call(self, inputs, training=False):
        sine_features = tf.sin(
            inputs[:, :, None] * self.frequency[None, :, :]
            + self.phase[None, :, :]
        )
        flattened = tf.reshape(
            sine_features,
            (tf.shape(inputs)[0], self.input_dim * self.grid_size),
        )
        return self.amplitudes(flattened)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "units": self.units,
                "grid_size": self.grid_size,
                "is_first": self.is_first,
                "add_bias": self.add_bias,
                "amplitude_seed": self.amplitude_seed,
            }
        )
        return config


@keras.utils.register_keras_serializable(
    package="snake_tkan_options", name="SineKANStack"
)
class SineKANStack(keras.layers.Layer):
    """Stack of SineKAN layers with explicit input and output dimensions."""

    def __init__(self, dimensions, grid_size=8, amplitude_seed=101, **kwargs):
        super().__init__(**kwargs)
        self.dimensions = tuple(dimensions)
        self.grid_size = grid_size
        self.amplitude_seed = amplitude_seed
        self.sine_layers = [
            SineKANLayer(
                output_dim,
                grid_size=grid_size,
                is_first=index == 0,
                amplitude_seed=amplitude_seed + index,
                name=f"sine_layer_{index}",
            )
            for index, output_dim in enumerate(self.dimensions[1:])
        ]

    def build(self, input_shape):
        current_dim = int(input_shape[-1])
        for layer in self.sine_layers:
            layer.build((None, current_dim))
            current_dim = layer.units
        super().build(input_shape)

    def call(self, inputs, training=False):
        outputs = inputs
        for layer in self.sine_layers:
            outputs = layer(outputs, training=training)
        return outputs

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "dimensions": self.dimensions,
                "grid_size": self.grid_size,
                "amplitude_seed": self.amplitude_seed,
            }
        )
        return config


@keras.utils.register_keras_serializable(
    package="snake_tkan_options", name="ExperimentalTKANCell"
)
class ExperimentalTKANCell(keras.layers.Layer):
    """TensorFlow TKAN cell with corrected multi-branch batch aggregation."""

    def __init__(
        self,
        units,
        branch_specs,
        sub_kan_input_dim,
        sub_kan_output_dim,
        independent_projection_initializers=False,
        seed=101,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.units = units
        self.branch_specs = tuple(branch_specs)
        self.sub_kan_input_dim = sub_kan_input_dim
        self.sub_kan_output_dim = sub_kan_output_dim
        self.independent_projection_initializers = (
            independent_projection_initializers
        )
        self.seed = seed
        self.kernel_initializer = keras.initializers.get("glorot_uniform")
        self.recurrent_initializer = keras.initializers.get("orthogonal")
        self.state_size = [units, units] + [
            sub_kan_output_dim for _ in self.branch_specs
        ]
        self.output_size = units
        self.branches = [
            self._make_branch(spec, index)
            for index, spec in enumerate(self.branch_specs)
        ]
        for index, branch in enumerate(self.branches):
            setattr(self, f"branch_{index}", branch)

    def _make_branch(self, spec, index):
        if spec["kind"] == "spline":
            return KANLinear(
                self.sub_kan_output_dim,
                grid_size=3,
                spline_order=spec["spline_order"],
                use_layernorm=True,
                name=f"spline_branch_{index}",
            )
        if spec["kind"] == "sine":
            return SineKANLayer(
                self.sub_kan_output_dim,
                grid_size=spec["grid_size"],
                is_first=True,
                amplitude_seed=self.seed + 100 + index,
                name=f"sine_branch_{index}",
            )
        if spec["kind"] == "deep_sine":
            return SineKANStack(
                spec["dimensions"],
                grid_size=spec["grid_size"],
                amplitude_seed=self.seed + 100 + 10 * index,
                name=f"deep_sine_branch_{index}",
            )

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        self.kernel = self.add_weight(
            name="kernel",
            shape=(input_dim, 3 * self.units),
            initializer=self.kernel_initializer,
        )
        self.recurrent_kernel = self.add_weight(
            name="recurrent_kernel",
            shape=(self.units, 3 * self.units),
            initializer=self.recurrent_initializer,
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
            shape=(len(self.branches), 2 * self.sub_kan_output_dim),
            initializer=self.recurrent_initializer,
        )

        shared_projection_initializer = self.recurrent_initializer
        input_projection_initializer = shared_projection_initializer
        state_projection_initializer = shared_projection_initializer
        if self.independent_projection_initializers:
            input_projection_initializer = keras.initializers.Orthogonal(
                seed=self.seed + 3
            )
            state_projection_initializer = keras.initializers.Orthogonal(
                seed=self.seed + 4
            )

        self.sub_tkan_recurrent_kernel_inputs = self.add_weight(
            name="sub_tkan_recurrent_kernel_inputs",
            shape=(len(self.branches), input_dim, self.sub_kan_input_dim),
            initializer=input_projection_initializer,
        )
        self.sub_tkan_recurrent_kernel_states = self.add_weight(
            name="sub_tkan_recurrent_kernel_states",
            shape=(
                len(self.branches),
                self.sub_kan_output_dim,
                self.sub_kan_input_dim,
            ),
            initializer=state_projection_initializer,
        )
        self.aggregated_weight = self.add_weight(
            name="aggregated_weight",
            shape=(len(self.branches) * self.sub_kan_output_dim, self.units),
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

    def call(self, inputs, states, training=False):
        previous_hidden = states[0]
        previous_cell = states[1]
        previous_branch_states = states[2:]

        gates = tf.matmul(inputs, self.kernel)
        gates += tf.matmul(previous_hidden, self.recurrent_kernel)
        gates += self.bias
        input_gate, forget_gate, candidate = tf.split(
            tf.sigmoid(gates), 3, axis=1
        )

        branch_outputs = []
        new_branch_states = []
        for index, (branch, branch_state) in enumerate(
            zip(self.branches, previous_branch_states)
        ):
            branch_input = tf.matmul(
                inputs, self.sub_tkan_recurrent_kernel_inputs[index]
            )
            branch_input += tf.matmul(
                branch_state, self.sub_tkan_recurrent_kernel_states[index]
            )
            branch_output = branch(branch_input, training=training)
            output_coefficient, state_coefficient = tf.split(
                self.sub_tkan_kernel[index], 2, axis=0
            )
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
            (tf.shape(inputs)[0], len(self.branches) * self.sub_kan_output_dim),
        )
        output_gate = tf.sigmoid(
            tf.matmul(flattened_outputs, self.aggregated_weight)
            + self.aggregated_bias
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
                for _ in self.branches
            ],
        ]

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "units": self.units,
                "branch_specs": self.branch_specs,
                "sub_kan_input_dim": self.sub_kan_input_dim,
                "sub_kan_output_dim": self.sub_kan_output_dim,
                "independent_projection_initializers": self.independent_projection_initializers,
                "seed": self.seed,
            }
        )
        return config
