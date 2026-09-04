"""Moss-anchored recurrent cell with optional TKAN memory and KAN output correction."""

import numpy as np
import keras
import tensorflow as tf


HIDDEN_UNITS = 64
BRANCH_INPUT_DIM = 4
BRANCH_OUTPUT_DIM = 8
GRID_SIZE = 8
NUM_BRANCHES = 5
LOCAL_SPIN_DIM = 2
SPIN_CONTEXT_DIM = 4 * LOCAL_SPIN_DIM

EXACT_MOSS = "exact_moss"
TKAN_MEMORY_ONLY = "tkan_memory_only"
KAN_OUTPUT_ONLY = "kan_output_only"
FULL_HYBRID = "full_hybrid"
ARMS = (EXACT_MOSS, TKAN_MEMORY_ONLY, KAN_OUTPUT_ONLY, FULL_HYBRID)


@keras.utils.register_keras_serializable(package="moss_carry_tkan_sequence")
class SineKANLayer(keras.layers.Layer):
    """The shallow 4-to-8 SineKAN transform used by the local Option-5 line."""

    def __init__(self, units=BRANCH_OUTPUT_DIM, grid_size=GRID_SIZE, seed=101, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.grid_size = grid_size
        self.seed = seed

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        self.input_dim = input_dim
        grid_phase = np.linspace(0.0, np.pi, self.grid_size, dtype=np.float32)[None, :]
        input_phase = np.linspace(0.0, np.pi, input_dim, dtype=np.float32)[:, None]
        grid_perturbation = (
            np.random.default_rng(42).uniform(size=(1, self.grid_size)).astype(np.float32)
            * (0.1 / self.grid_size)
        )
        input_perturbation = (
            np.random.default_rng(42).uniform(size=(input_dim, 1)).astype(np.float32)
            * (0.1 / input_dim)
        )
        phase = grid_phase + input_phase + grid_perturbation + input_perturbation
        self.phase = self.add_weight(
            name="phase",
            shape=(input_dim, self.grid_size),
            initializer=keras.initializers.Constant(phase),
            trainable=False,
        )
        frequency = np.broadcast_to(
            np.arange(1, self.grid_size + 1, dtype=np.float32)[None, :],
            (input_dim, self.grid_size),
        ).copy()
        self.frequency = self.add_weight(
            name="frequency",
            shape=(input_dim, self.grid_size),
            initializer=keras.initializers.Constant(frequency),
            trainable=True,
        )
        self.amplitudes = keras.layers.Dense(
            self.units,
            kernel_initializer=keras.initializers.LecunNormal(seed=self.seed),
            bias_initializer="zeros",
            name="amplitudes",
        )
        self.amplitudes.build((None, input_dim * self.grid_size))
        super().build(input_shape)

    def call(self, inputs, training=False):
        del training
        features = tf.sin(
            inputs[:, :, None] * self.frequency[None, :, :]
            + self.phase[None, :, :]
        )
        flattened = tf.reshape(
            features,
            (tf.shape(inputs)[0], self.input_dim * self.grid_size),
        )
        return self.amplitudes(flattened)


@keras.utils.register_keras_serializable(package="moss_carry_tkan_sequence")
class MossCarryTKANCell(keras.layers.Layer):
    """Exact Moss anchor plus zero-start TKAN-memory and KAN-output paths."""

    def __init__(self, arm, seed=101, **kwargs):
        super().__init__(**kwargs)
        if arm not in ARMS:
            raise ValueError(f"unknown arm: {arm}")
        self.arm = arm
        self.seed = seed
        self.units = HIDDEN_UNITS
        self.num_branches = NUM_BRANCHES
        self.branch_input_dim = BRANCH_INPUT_DIM
        self.branch_output_dim = BRANCH_OUTPUT_DIM
        self.grid_size = GRID_SIZE
        self.memory_mask = tf.constant(
            1.0 if arm in (TKAN_MEMORY_ONLY, FULL_HYBRID) else 0.0,
            tf.float32,
        )
        self.output_kan_mask = tf.constant(
            1.0 if arm in (KAN_OUTPUT_ONLY, FULL_HYBRID) else 0.0,
            tf.float32,
        )
        self.branches = [
            SineKANLayer(seed=seed + 100 + index, name=f"sine_branch_{index}")
            for index in range(self.num_branches)
        ]
        for index, branch in enumerate(self.branches):
            setattr(self, f"branch_{index}", branch)

    def build(self, input_shape):
        hidden_context_dim = 4 * self.units
        full_context_dim = SPIN_CONTEXT_DIM + hidden_context_dim
        branch_context_dim = self.num_branches * self.branch_output_dim

        self.moss_candidate_kernel = self.add_weight(
            name="moss_candidate_kernel",
            shape=(full_context_dim, self.units),
            initializer="zeros",
        )
        self.moss_candidate_bias = self.add_weight(
            name="moss_candidate_bias", shape=(self.units,), initializer="zeros"
        )
        self.moss_update_kernel = self.add_weight(
            name="moss_update_kernel",
            shape=(full_context_dim, self.units),
            initializer="zeros",
        )
        self.moss_update_bias = self.add_weight(
            name="moss_update_bias", shape=(self.units,), initializer="zeros"
        )
        self.merge_kernel = self.add_weight(
            name="merge_kernel",
            shape=(hidden_context_dim, self.units),
            initializer="zeros",
        )

        self.tkan_input_kernel = self.add_weight(
            name="tkan_input_kernel",
            shape=(SPIN_CONTEXT_DIM, 3 * self.units),
            initializer=keras.initializers.GlorotUniform(seed=self.seed + 20),
        )
        self.tkan_hidden_kernel = self.add_weight(
            name="tkan_hidden_kernel",
            shape=(hidden_context_dim, 3 * self.units),
            initializer=keras.initializers.Orthogonal(seed=self.seed + 25),
        )
        gate_bias = np.concatenate(
            (
                np.zeros(self.units, np.float32),
                np.full(self.units, 0.5, np.float32),
                np.zeros(self.units, np.float32),
            )
        )
        self.tkan_bias = self.add_weight(
            name="tkan_bias",
            shape=(3 * self.units,),
            initializer=keras.initializers.Constant(gate_bias),
        )

        self.branch_spin_kernel = self.add_weight(
            name="branch_spin_kernel",
            shape=(self.num_branches, SPIN_CONTEXT_DIM, self.branch_input_dim),
            initializer=keras.initializers.GlorotUniform(seed=self.seed + 21),
        )
        self.branch_state_kernel = self.add_weight(
            name="branch_state_kernel",
            shape=(
                self.num_branches,
                self.branch_output_dim,
                self.branch_input_dim,
            ),
            initializer=keras.initializers.GlorotUniform(seed=self.seed + 22),
        )
        self.branch_state_coefficients = self.add_weight(
            name="branch_state_coefficients",
            shape=(self.num_branches, 2 * self.branch_output_dim),
            initializer=keras.initializers.GlorotUniform(seed=self.seed + 23),
        )
        self.output_kan_weight = self.add_weight(
            name="output_kan_weight",
            shape=(branch_context_dim, self.units),
            initializer=keras.initializers.GlorotUniform(seed=self.seed + 24),
        )
        self.output_kan_bias = self.add_weight(
            name="output_kan_bias", shape=(self.units,), initializer="zeros"
        )
        self.memory_gain = self.add_weight(
            name="memory_gain",
            shape=(),
            initializer="zeros",
        )
        self.output_kan_gain = self.add_weight(
            name="output_kan_gain",
            shape=(),
            initializer="zeros",
        )
        for branch in self.branches:
            branch.build((None, self.branch_input_dim))
        super().build(input_shape)

    def initial_states(self, batch_size):
        cell_state = tf.zeros((batch_size, self.units), tf.float32)
        branch_states = [
            tf.zeros((batch_size, self.branch_output_dim), tf.float32)
            for _ in range(self.num_branches)
        ]
        return cell_state, branch_states

    def branch_forward(self, spin_context, branch_states, training=False):
        outputs = []
        new_states = []
        for index, (branch, branch_state) in enumerate(
            zip(self.branches, branch_states)
        ):
            branch_input = tf.matmul(
                spin_context, self.branch_spin_kernel[index]
            )
            branch_input += tf.matmul(
                branch_state, self.branch_state_kernel[index]
            )
            branch_output = branch(branch_input, training=training)
            output_coefficient, state_coefficient = tf.split(
                self.branch_state_coefficients[index], 2, axis=0
            )
            new_state = (
                output_coefficient * branch_output
                + state_coefficient * branch_state
            )
            outputs.append(branch_output)
            new_states.append(new_state)
        context = tf.reshape(
            tf.transpose(tf.stack(outputs, axis=0), perm=(1, 0, 2)),
            (tf.shape(spin_context)[0], self.num_branches * self.branch_output_dim),
        )
        return context, new_states

    def call(
        self,
        spin_inputs,
        hidden_states,
        previous_cell,
        branch_states,
        training=False,
    ):
        spin_context = tf.concat(tuple(spin_inputs), axis=1)
        hidden_context = tf.concat(tuple(hidden_states), axis=1)
        full_context = tf.concat((spin_context, hidden_context), axis=1)

        moss_candidate = tf.tanh(
            tf.matmul(full_context, self.moss_candidate_kernel)
            + self.moss_candidate_bias
        )
        moss_update_logit = (
            tf.matmul(full_context, self.moss_update_kernel)
            + self.moss_update_bias
        )
        carried = tf.matmul(hidden_context, self.merge_kernel)

        input_logit, forget_logit, cell_candidate_logit = tf.split(
            tf.matmul(spin_context, self.tkan_input_kernel)
            + tf.matmul(hidden_context, self.tkan_hidden_kernel)
            + self.tkan_bias,
            3,
            axis=1,
        )
        input_gate = tf.sigmoid(input_logit)
        forget_gate = tf.sigmoid(forget_logit)
        cell_candidate = tf.sigmoid(cell_candidate_logit)
        cell_state = (
            forget_gate * previous_cell + input_gate * cell_candidate
        )
        effective_memory_gain = self.memory_mask * self.memory_gain
        memory_value = (
            (1.0 - effective_memory_gain) * moss_candidate
            + effective_memory_gain * tf.tanh(cell_state)
        )

        branch_context, new_branch_states = self.branch_forward(
            spin_context, branch_states, training=training
        )
        kan_logit = (
            tf.matmul(branch_context, self.output_kan_weight)
            + self.output_kan_bias
        )
        effective_output_kan_gain = self.output_kan_mask * self.output_kan_gain
        output_gate = tf.sigmoid(
            moss_update_logit + effective_output_kan_gain * kan_logit
        )
        hidden = output_gate * memory_value + (1.0 - output_gate) * carried
        return hidden, cell_state, new_branch_states


@keras.utils.register_keras_serializable(package="moss_carry_tkan_sequence")
class PeriodicMossCarryTKAN(keras.Model):
    """Periodic four-direction wrapper with one global TKAN cell/q bundle."""

    def __init__(self, lattice_size, arm, seed=101, **kwargs):
        super().__init__(**kwargs)
        self.lattice_size = lattice_size
        self.num_spins = lattice_size * lattice_size
        self.arm = arm
        self.seed = seed
        keras.utils.set_random_seed(seed)
        self.cell = MossCarryTKANCell(
            arm=arm,
            seed=seed,
            name=f"moss_carry_tkan_cell_{arm}",
        )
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
        cell_state, branch_states = self.cell.initial_states(1)
        self.cell(
            zero_spin_inputs,
            zero_hidden_states,
            cell_state,
            branch_states,
            training=False,
        )
        self.readout(tf.zeros((1, HIDDEN_UNITS), tf.float32))

    @property
    def parameter_count(self):
        return sum(int(np.prod(variable.shape)) for variable in self.trainable_variables)

    @property
    def nontrainable_parameter_count(self):
        return sum(int(np.prod(variable.shape)) for variable in self.non_trainable_variables)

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
        cell_state, branch_states = self.cell.initial_states(batch_size)
        logits = [None for _ in range(self.num_spins)]
        for y in range(self.lattice_size):
            for x in self._scan_x(y):
                neighbour_spins, neighbour_hidden = self._neighbours(
                    x, y, spin_inputs, hidden_states
                )
                hidden, cell_state, branch_states = self.cell(
                    neighbour_spins,
                    neighbour_hidden,
                    cell_state,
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
