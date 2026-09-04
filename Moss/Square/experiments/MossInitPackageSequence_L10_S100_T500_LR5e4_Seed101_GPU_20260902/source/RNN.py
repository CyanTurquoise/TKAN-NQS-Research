import random
from abc import ABC

import numpy as np
import tensorflow as tf

from symmetries import get_C4v_square


def get_rnn_cell(name):
    if name == 'MDGRU':
        return MDGRU
    elif name == 'MDPeriodic':
        return MDPeriodic
    elif name == 'MDStandardGRU':
        return MDStandardGRU
    elif name == 'MDStandardGRUKANReset':
        return MDStandardGRUKANReset
    elif name == 'MDDirectDirectionalGRU':
        return MDDirectDirectionalGRU
    elif name == 'MDFactorialDirectGRU':
        return MDFactorialDirectGRU
    else:
        return NotImplementedError


class MDGRU(tf.keras.layers.SimpleRNNCell):
    """
    An implementation of a 2D tensorized GRU RNN cell
    """

    def __init__(self, num_units=None, local_hilbert_size=None, name=None, dtype=None):
        super(MDGRU, self).__init__(units=num_units, name=name)
        # save class variables
        self._input_size = local_hilbert_size
        self._num_units = num_units
        self._state_size = num_units
        self._output_size = local_hilbert_size
        self._dtype = dtype
        self.kernel_initializer = tf.keras.initializers.VarianceScaling(scale=1.0,
                                                                        mode="fan_avg",
                                                                        distribution="uniform")

    def build(self, input_shape):
        self.W = self.add_weight(name="W_" + self.name, shape=[self.units, 2 * self.units, 2 * self._input_size],
                                 initializer=self.kernel_initializer,
                                 dtype=self.dtype)

        self.b = self.add_weight(name="b_" + self.name, shape=[self.units],
                                 initializer=self.kernel_initializer,
                                 dtype=self.dtype)

        self.Wg = self.add_weight(name="Wg_" + self.name, shape=[self.units, 2 * self.units, 2 * self._input_size],
                                  initializer=self.kernel_initializer,
                                  dtype=self.dtype)

        self.bg = self.add_weight(name="bg_" + self.name, shape=[self.units],
                                  initializer=self.kernel_initializer,
                                  dtype=self.dtype)

        self.Wmerge = self.add_weight(name="Wmerge_" + self.name, shape=[2 * self.units, self.units],
                                      initializer=self.kernel_initializer,
                                      dtype=self.dtype)

    def call(self, inputs, states, training=False):
        inputstate_mul = tf.einsum('ij,ik->ijk', tf.concat((states[0], states[1]), 1),
                                   tf.concat((inputs[0], inputs[1]), 1))

        # prepare input linear combination
        state_mul = tf.einsum('ijk,ajk -> ia', inputstate_mul, self.W)
        state_mulg = tf.einsum('ijk,ajk -> ia', inputstate_mul, self.Wg)

        u = tf.nn.sigmoid(state_mulg + self.bg)
        state_tilda = tf.nn.tanh(state_mul + self.b)  # [batch_sz, num_units]

        new_state = u * state_tilda + (1. - u) * tf.matmul(tf.concat(states, 1), self.Wmerge)
        output = new_state
        return output, new_state


class MDPeriodic(tf.keras.layers.SimpleRNNCell):
    """
    An implementation of a 2D periodic GRU RNN cell
    """

    def __init__(self, num_units=None, local_hilbert_size=None, name=None, dtype=None):
        super(MDPeriodic, self).__init__(units=num_units, name=name)
        self._input_size = local_hilbert_size
        self._num_units = num_units
        self._state_size = num_units
        self._output_size = local_hilbert_size
        self._dtype = dtype
        self.kernel_initializer = tf.keras.initializers.VarianceScaling(scale=1.0,
                                                                        mode="fan_avg",
                                                                        distribution="uniform")

    def build(self, input_shape):
        self.W = self.add_weight(name="W_" + self.name, shape=[4 * (self.units + self._input_size), self.units],
                                 initializer=self.kernel_initializer,
                                 dtype=self.dtype)

        self.b = self.add_weight(name="b_" + self.name, shape=[self.units],
                                 initializer=self.kernel_initializer,
                                 dtype=self.dtype)

        self.Wg = self.add_weight(name="Wg_" + self.name, shape=[4 * (self.units + self._input_size), self.units],
                                  initializer=self.kernel_initializer,
                                  dtype=self.dtype)

        self.bg = self.add_weight(name="bg_" + self.name, shape=[self.units],
                                  initializer=self.kernel_initializer,
                                  dtype=self.dtype)

        self.Wmerge = self.add_weight(name="Wmerge_" + self.name, shape=[4 * self.units, self.units],
                                      initializer=self.kernel_initializer,
                                      dtype=self.dtype)

    def call(self, inputs, states, training=False):
        state_mul = tf.matmul(
            tf.concat([inputs[0], inputs[1], inputs[2], inputs[3], states[0], states[1], states[2], states[3]], 1),
            self.W)  # [batch_sz, num_units]

        state_mulg = tf.matmul(
            tf.concat([inputs[0], inputs[1], inputs[2], inputs[3], states[0], states[1], states[2], states[3]], 1),
            self.Wg)  # [batch_sz, num_units]

        state_tilda = tf.nn.tanh(state_mul + self.b)  # [batch_sz, num_units]
        u = tf.nn.sigmoid(state_mulg + self.bg)

        new_state = u * state_tilda + (1. - u) * tf.matmul(tf.concat(states, 1), self.Wmerge)
        output = new_state
        return output, new_state


class SineKANResetCorrection(tf.keras.layers.Layer):
    """Spin-only SineKAN correction for a conventional GRU reset gate."""

    def __init__(self, units, input_size, grid_size=8, seed=101, name=None, dtype=None):
        super(SineKANResetCorrection, self).__init__(name=name, dtype=dtype)
        self.units = units
        self.input_size = input_size
        self.grid_size = grid_size
        self.seed = seed

    def build(self, input_shape):
        grid_phase = np.linspace(0.0, np.pi, self.grid_size, dtype=np.float32)[None, :]
        input_phase = np.linspace(0.0, np.pi, self.input_size, dtype=np.float32)[:, None]
        grid_perturbation = (
            np.random.default_rng(42).uniform(size=(1, self.grid_size)).astype(np.float32)
            * (0.1 / self.grid_size)
        )
        input_perturbation = (
            np.random.default_rng(42).uniform(size=(self.input_size, 1)).astype(np.float32)
            * (0.1 / self.input_size)
        )
        phase = grid_phase + input_phase + grid_perturbation + input_perturbation
        self.phase = self.add_weight(
            name="phase_" + self.name,
            shape=(self.input_size, self.grid_size),
            initializer=tf.keras.initializers.Constant(phase),
            trainable=False,
            dtype=self.dtype,
        )
        frequency = np.broadcast_to(
            np.arange(1, self.grid_size + 1, dtype=np.float32)[None, :],
            (self.input_size, self.grid_size),
        ).copy()
        self.frequency = self.add_weight(
            name="frequency_" + self.name,
            shape=(self.input_size, self.grid_size),
            initializer=tf.keras.initializers.Constant(frequency),
            trainable=True,
            dtype=self.dtype,
        )
        self.amplitudes = tf.keras.layers.Dense(
            self.units,
            kernel_initializer=tf.keras.initializers.LecunNormal(seed=self.seed),
            bias_initializer="zeros",
            name="amplitudes_" + self.name,
            dtype=self.dtype,
        )
        self.amplitudes.build((None, self.input_size * self.grid_size))
        super(SineKANResetCorrection, self).build(input_shape)

    def call(self, inputs):
        features = tf.sin(
            inputs[:, :, None] * self.frequency[None, :, :]
            + self.phase[None, :, :]
        )
        flattened = tf.reshape(
            features,
            (tf.shape(inputs)[0], self.input_size * self.grid_size),
        )
        return self.amplitudes(flattened)


class MDStandardGRU(tf.keras.layers.SimpleRNNCell):
    """Conventional GRU core with the periodic Moss four-direction interface."""

    use_kan_reset = False

    def __init__(self, num_units=None, local_hilbert_size=None, seed=111, name=None, dtype=None):
        super(MDStandardGRU, self).__init__(units=num_units, name=name)
        self._input_size = local_hilbert_size
        self._num_units = num_units
        self._state_size = num_units
        self._output_size = local_hilbert_size
        self._dtype = dtype
        self.seed = seed

    def initializer(self, offset):
        return tf.keras.initializers.VarianceScaling(
            scale=1.0,
            mode="fan_avg",
            distribution="uniform",
            seed=self.seed + offset,
        )

    def build(self, input_shape):
        spin_size = 4 * self._input_size
        hidden_size = self.units
        self.Wmerge = self.add_weight(
            name="Wmerge_" + self.name,
            shape=[4 * hidden_size, hidden_size],
            initializer=self.initializer(1),
            dtype=self.dtype,
        )
        self.Wz = self.add_weight(
            name="Wz_" + self.name,
            shape=[spin_size, hidden_size],
            initializer=self.initializer(2),
            dtype=self.dtype,
        )
        self.Uz = self.add_weight(
            name="Uz_" + self.name,
            shape=[hidden_size, hidden_size],
            initializer=self.initializer(3),
            dtype=self.dtype,
        )
        self.bz = self.add_weight(
            name="bz_" + self.name,
            shape=[hidden_size],
            initializer=self.initializer(4),
            dtype=self.dtype,
        )
        self.Wr = self.add_weight(
            name="Wr_" + self.name,
            shape=[spin_size, hidden_size],
            initializer=self.initializer(5),
            dtype=self.dtype,
        )
        self.Ur = self.add_weight(
            name="Ur_" + self.name,
            shape=[hidden_size, hidden_size],
            initializer=self.initializer(6),
            dtype=self.dtype,
        )
        self.br = self.add_weight(
            name="br_" + self.name,
            shape=[hidden_size],
            initializer=self.initializer(7),
            dtype=self.dtype,
        )
        self.Wh = self.add_weight(
            name="Wh_" + self.name,
            shape=[spin_size, hidden_size],
            initializer=self.initializer(8),
            dtype=self.dtype,
        )
        self.Uh = self.add_weight(
            name="Uh_" + self.name,
            shape=[hidden_size, hidden_size],
            initializer=self.initializer(9),
            dtype=self.dtype,
        )
        self.bh = self.add_weight(
            name="bh_" + self.name,
            shape=[hidden_size],
            initializer=self.initializer(10),
            dtype=self.dtype,
        )
        if self.use_kan_reset:
            self.reset_branch_spin_kernel = self.add_weight(
                name="reset_branch_spin_kernel_" + self.name,
                shape=[5, spin_size, 4],
                initializer=self.initializer(11),
                dtype=self.dtype,
            )
            self.reset_branches = [
                SineKANResetCorrection(
                    units=8,
                    input_size=4,
                    grid_size=8,
                    seed=self.seed + 100 + index,
                    name=f"reset_kan_{index}_" + self.name,
                    dtype=self.dtype,
                )
                for index in range(5)
            ]
            for branch in self.reset_branches:
                branch.build((None, 4))
            self.reset_kan_weight = self.add_weight(
                name="reset_kan_weight_" + self.name,
                shape=[40, hidden_size],
                initializer="zeros",
                dtype=self.dtype,
            )

    def call(self, inputs, states, training=False):
        spin_context = tf.concat(inputs, axis=1)
        merged_state = tf.matmul(tf.concat(states, axis=1), self.Wmerge)
        update = tf.nn.sigmoid(
            tf.matmul(spin_context, self.Wz)
            + tf.matmul(merged_state, self.Uz)
            + self.bz
        )
        reset_preactivation = (
            tf.matmul(spin_context, self.Wr)
            + tf.matmul(merged_state, self.Ur)
            + self.br
        )
        if self.use_kan_reset:
            branch_outputs = []
            for index, branch in enumerate(self.reset_branches):
                branch_input = tf.matmul(
                    spin_context,
                    self.reset_branch_spin_kernel[index],
                )
                branch_outputs.append(branch(branch_input))
            branch_context = tf.reshape(
                tf.transpose(tf.stack(branch_outputs, axis=0), perm=(1, 0, 2)),
                (tf.shape(spin_context)[0], 40),
            )
            reset_preactivation += tf.matmul(branch_context, self.reset_kan_weight)
        reset = tf.nn.sigmoid(reset_preactivation)
        candidate = tf.nn.tanh(
            tf.matmul(spin_context, self.Wh)
            + tf.matmul(reset * merged_state, self.Uh)
            + self.bh
        )
        new_state = update * candidate + (1.0 - update) * merged_state
        return new_state, new_state


class MDStandardGRUKANReset(MDStandardGRU):
    """Conventional GRU with a zero-initialized SineKAN reset correction."""

    use_kan_reset = True


class MDDirectDirectionalGRU(tf.keras.layers.SimpleRNNCell):
    """GRU with direct projections of all four directional hidden states."""

    def __init__(self, num_units=None, local_hilbert_size=None, seed=111, name=None, dtype=None):
        super(MDDirectDirectionalGRU, self).__init__(units=num_units, name=name)
        self._input_size = local_hilbert_size
        self._num_units = num_units
        self._state_size = num_units
        self._output_size = local_hilbert_size
        self._dtype = dtype
        self.seed = seed

    def initializer(self, offset):
        return tf.keras.initializers.VarianceScaling(
            scale=1.0,
            mode="fan_avg",
            distribution="uniform",
            seed=self.seed + offset,
        )

    def build(self, input_shape):
        context_size = 4 * (self.units + self._input_size)
        self.Wupdate = self.add_weight(
            name="Wupdate_" + self.name,
            shape=[context_size, self.units],
            initializer=self.initializer(1),
            dtype=self.dtype,
        )
        self.bupdate = self.add_weight(
            name="bupdate_" + self.name,
            shape=[self.units],
            initializer=self.initializer(2),
            dtype=self.dtype,
        )
        self.Wreset = self.add_weight(
            name="Wreset_" + self.name,
            shape=[context_size, self.units],
            initializer=self.initializer(3),
            dtype=self.dtype,
        )
        self.breset = self.add_weight(
            name="breset_" + self.name,
            shape=[self.units],
            initializer=self.initializer(4),
            dtype=self.dtype,
        )
        self.Wcandidate = self.add_weight(
            name="Wcandidate_" + self.name,
            shape=[context_size, self.units],
            initializer=self.initializer(5),
            dtype=self.dtype,
        )
        self.bcandidate = self.add_weight(
            name="bcandidate_" + self.name,
            shape=[self.units],
            initializer=self.initializer(6),
            dtype=self.dtype,
        )
        self.Wmerge = self.add_weight(
            name="Wmerge_" + self.name,
            shape=[4 * self.units, self.units],
            initializer=self.initializer(7),
            dtype=self.dtype,
        )

    def call(self, inputs, states, training=False):
        spin_context = tf.concat(inputs, axis=1)
        state_context = tf.concat(states, axis=1)
        direct_context = tf.concat((spin_context, state_context), axis=1)
        update = tf.nn.sigmoid(
            tf.matmul(direct_context, self.Wupdate) + self.bupdate
        )
        reset = tf.nn.sigmoid(
            tf.matmul(direct_context, self.Wreset) + self.breset
        )
        reset_state_context = tf.concat(
            tuple(reset * state for state in states),
            axis=1,
        )
        candidate_context = tf.concat(
            (spin_context, reset_state_context),
            axis=1,
        )
        candidate = tf.nn.tanh(
            tf.matmul(candidate_context, self.Wcandidate) + self.bcandidate
        )
        carried_state = tf.matmul(state_context, self.Wmerge)
        new_state = update * candidate + (1.0 - update) * carried_state
        return new_state, new_state


class MDFactorialDirectGRU(tf.keras.layers.SimpleRNNCell):
    """Direct GRU with fixed reset strength for the initialization factorial."""

    def __init__(self, num_units=None, local_hilbert_size=None, reset_alpha=0.0,
                 seed=111, name=None, dtype=None):
        super(MDFactorialDirectGRU, self).__init__(units=num_units, name=name)
        self._input_size = local_hilbert_size
        self._num_units = num_units
        self._state_size = num_units
        self._output_size = local_hilbert_size
        self._dtype = dtype
        self.reset_alpha = float(reset_alpha)
        self.seed = seed

    def build(self, input_shape):
        context_size = 4 * (self.units + self._input_size)
        zeros = tf.keras.initializers.Zeros()
        self.Wcandidate = self.add_weight(
            name="Wcandidate_" + self.name,
            shape=[context_size, self.units],
            initializer=zeros,
            dtype=self.dtype,
        )
        self.bcandidate = self.add_weight(
            name="bcandidate_" + self.name,
            shape=[self.units],
            initializer=zeros,
            dtype=self.dtype,
        )
        self.Wupdate = self.add_weight(
            name="Wupdate_" + self.name,
            shape=[context_size, self.units],
            initializer=zeros,
            dtype=self.dtype,
        )
        self.bupdate = self.add_weight(
            name="bupdate_" + self.name,
            shape=[self.units],
            initializer=zeros,
            dtype=self.dtype,
        )
        self.Wreset = self.add_weight(
            name="Wreset_" + self.name,
            shape=[context_size, self.units],
            initializer=zeros,
            dtype=self.dtype,
        )
        self.breset = self.add_weight(
            name="breset_" + self.name,
            shape=[self.units],
            initializer=zeros,
            dtype=self.dtype,
        )
        self.Wmerge = self.add_weight(
            name="Wmerge_" + self.name,
            shape=[4 * self.units, self.units],
            initializer=zeros,
            dtype=self.dtype,
        )

    def components(self, inputs, states):
        spin_context = tf.concat(inputs, axis=1)
        state_context = tf.concat(states, axis=1)
        direct_context = tf.concat((spin_context, state_context), axis=1)
        update_preactivation = (
            tf.matmul(direct_context, self.Wupdate) + self.bupdate
        )
        reset_preactivation = (
            tf.matmul(direct_context, self.Wreset) + self.breset
        )
        update = tf.nn.sigmoid(update_preactivation)
        reset = tf.nn.sigmoid(reset_preactivation)
        alpha = tf.cast(self.reset_alpha, direct_context.dtype)
        effective_reset = 1.0 + alpha * (reset - 1.0)
        reset_state_context = tf.concat(
            tuple(effective_reset * state for state in states),
            axis=1,
        )
        candidate_context = tf.concat(
            (spin_context, reset_state_context),
            axis=1,
        )
        candidate_preactivation = (
            tf.matmul(candidate_context, self.Wcandidate) + self.bcandidate
        )
        candidate = tf.nn.tanh(candidate_preactivation)
        carried_state = tf.matmul(state_context, self.Wmerge)
        new_state = update * candidate + (1.0 - update) * carried_state
        return {
            "new_state": new_state,
            "update": update,
            "reset": reset,
            "effective_reset": effective_reset,
            "candidate": candidate,
            "update_preactivation": update_preactivation,
            "candidate_preactivation": candidate_preactivation,
            "state_context": state_context,
            "reset_state_context": reset_state_context,
        }

    def call(self, inputs, states, training=False):
        new_state = self.components(inputs, states)["new_state"]
        return new_state, new_state


class RNNWavefunction(ABC):
    def __init__(self, local_hilbert_space: int, num_sites: int, boundary_condition='open',
                 tf_dtype=tf.float32):
        """
        Abstract RNNWavefunction class that contains reusable functions across all RNNs

        Args:
            local_hilbert_space: The local Hilbert space per RNN cell or "super site"
            num_sites: The number of sites in the lattice
            boundary condition: what kind of boundary conditions, determines which RNN subclass to use
            tf_dtype: tensorflow data type to be used in the RNN

        """

        self.local_hilbert_space = local_hilbert_space
        self.N_spins = num_sites
        self.tf_dtype = tf_dtype
        if self.local_hilbert_space > 2:
            raise NotImplementedError
        assert boundary_condition in ["open",
                                      "periodic"], f'Lattice must be "open" or "periodic" received {boundary_condition}'

        if boundary_condition == "open":
            self.apply_symmetries = get_C4v_square(num_sites)
        else:
            self.apply_symmetries = get_C4v_square(num_sites)

        tf.keras.backend.set_floatx(tf_dtype.name)

    @staticmethod
    def heavyside(inputs):
        """
       Apply the heavyside function elementwise to the input.

       Args:
           inputs: A Tensor of any shape.

       Returns:
           A Tensor with the heavyside applied elementwise.
       """
        sign = tf.sign(tf.sign(inputs) + 0.1)
        return 0.5 * (sign + 1.0)

    @staticmethod
    def l1_normalize(inputs, axis=1):
        """
        Apply L1 normalization with respect over a certain axis.

        Args:
            inputs: A Tensor of any shape.
            axis: Axis over which to apply the normalization. Default axis is 1.

        Returns:
            A Tensor normalized along the specified axis.
        """
        sum_ = tf.reduce_sum(inputs, axis=axis)
        inv_sum = tf.math.divide(1, sum_ + 1e-5)
        norm_input = tf.math.multiply(inv_sum[:, tf.newaxis], inputs)
        return norm_input

    @staticmethod
    def regularized_identity(inputs, epsilon=1e-5):
        """
        Apply the regularized identity to a certain input.

        Args:
            inputs: A Tensor of any shape.
            epsilon: Regularization constant to make sure the square root is not negative. Default is 1e-5.

        Returns:
            A regularized tensor.
        """
        sign = tf.sign(tf.sign(inputs) + 0.1)  # tf.sign(0) = 0, this is a way to cure that since I want tf.sign(0) = 1
        return tf.stop_gradient(sign) * tf.sqrt(inputs ** 2 + epsilon ** 2)

    def mag_normalization(self, probs, num_up, num_generated_spins):
        """
        Enforce that the probabilities of creating samples with Mz != 0 are zero.

        Args:
            probs: probabilities that the spin is 0 or 1
            num_up: number of spins sampled 1 so far in the autoregressive sequence
            num_generated_spins: number of spens that have been sampled so far in the autoregressive sequence

        Returns:
            Tensor of size (num_samples, local_hilbert_space) with output probabilities reweighted if necessary
            such that Mz=0 is conserved.
        """
        num_samples = probs.shape[0]
        num_down = num_generated_spins - num_up
        activations_up = self.heavyside(((self.N_spins) // 2 - 1) - num_up)
        activations_down = self.heavyside(((self.N_spins) // 2 - 1) - num_down)
        probs = probs * tf.cast(tf.stack([activations_down, activations_up], axis=1), self.tf_dtype)
        probs = probs / (tf.reshape(tf.norm(tensor=probs, axis=1, ord=1), [num_samples, 1]))  # l1 normalizing

        return probs

    def average_symmetries(self, log_probs, total_phases, num_symmetries: int, num_samples: int):
        """
        Average the amplitudes over the different discrete symmetries.

        Args:
            log_probs: A Tensor of shape (num_symmetries*num_samples,) containing the log-probabilities of the samples.
            total_phases: A Tensor of shape (num_symmetries*num_samples,) containing the phases of the samples.
            num_samples: The number of samples drawn.

        Returns:
            A Tensor of shape (num_samples,) containing the averaged log-probs of the samples.
            A Tensor of shape (num_samples,) containing the averaged log-amplitudes of the samples.
        """

        log_probs = tf.reshape(log_probs, (num_symmetries, num_samples))
        log_num_symmetries = tf.math.log(tf.cast(num_symmetries, dtype=log_probs.dtype))
        log_probs = tf.math.reduce_logsumexp(log_probs - log_num_symmetries, axis=0)

        return log_probs, tf.complex(0.5 * log_probs, tf.reshape(total_phases, (num_symmetries, num_samples))[0])

    def softsign(self, inputs):
        """
        Apply the softsign function elementwise to the input.

        Args:
            inputs: A Tensor of any shape.

        Returns:
            A tensor with the softsign applied elementwise.
        """
        return tf.constant(np.pi, dtype=self.tf_dtype) * (tf.keras.activations.softsign(inputs))

    def sample(self, num_samples: int):
        """Should return a tensor of the form (Nsamples, Nspins)"""
        raise NotImplementedError

    def log_probsamps(self, samples, symmetrize: bool):
        """Should return a tensor of the form (Nsamples, )"""
        raise NotImplementedError


class cMDRNNWavefunction(RNNWavefunction):
    def __init__(self,
                 systemsize_x: int, systemsize_y: int,
                 units: int, local_hilbert_space: int = 2,
                 cell=MDGRU,
                 use_complex=False,
                 h_symmetries=True,
                 seed=111,
                 kernel_initializer='glorot_uniform',
                 tf_dtype=tf.float32):

        """
        systemsize_x, systemsize_y:  int
                     number of sites in x, y directions
        num_units:   int
                     number of memory num_units (length of hidden vector)
        local_hilbert_space: int
                     size of the local hilbet space
                     (related to the number of spins per site, which
                     is related to the lattice of interest)
        cell:        a tensorflow RNN cell
        activation:  activation of the RNN cell
        seed:        pseudo-random number generator
        h_symmetries: bool
                     determines whether HAMILTONIAN symmetries are
                     enforced during the sampling step
        l_symmetries: bool
                     determines whether LATTICE symmetries are
                     enforced during the sampling step
        kernel_initializer: str
                     indicates how the model is initialized
        """

        self.Nx = systemsize_x
        self.Ny = systemsize_y

        super().__init__(local_hilbert_space, self.Nx * self.Ny, 'open', tf_dtype)

        self.use_complex = use_complex
        self.h_symmetries = h_symmetries
        self.log_cutoff = 1e-10

        random.seed(seed)  # `python` built-in pseudo-random generator
        np.random.seed(seed)  # numpy pseudo-random generator
        tf.random.set_seed(seed)  # tensorflow pseudo-random generator

        self.rnn = cell(num_units=units, local_hilbert_size=local_hilbert_space, name=f"RNN", dtype=self.tf_dtype)
        self.dense = tf.keras.layers.Dense(local_hilbert_space, name=f'RNNWF_dense', dtype=self.tf_dtype,
                                           kernel_initializer=kernel_initializer,
                                           bias_initializer=kernel_initializer)
        if self.use_complex:
            self.dense_phase = tf.keras.layers.Dense(local_hilbert_space, name=f'RNNWF_dense_phase',
                                                     dtype=self.tf_dtype,
                                                     kernel_initializer=kernel_initializer,
                                                     bias_initializer=kernel_initializer)

    def sample(self, num_samples):

        """
            generate samples from a probability distribution parametrized by a recurrent network
            ------------------------------------------------------------------------
            num_samples:     int
                             number of samples to be produced

            ------------------------------------------------------------------------
            Returns:        samples
                            tf.Tensor of shape (num_samples, Nx * Ny)
        """

        samples = [[[] for nx in range(self.Nx)] for ny in range(self.Ny)]
        rnn_states = {}
        inputs = {}
        for ny in range(-2, self.Ny):  # Loop over the number of sites
            for nx in range(-2, self.Nx + 2):
                rnn_states[f"{nx}{ny}"] = self.rnn.get_initial_state(batch_size=num_samples, dtype=self.tf_dtype)
                inputs[f"{nx}{ny}"] = tf.zeros((num_samples, self.local_hilbert_space),
                                               dtype=self.tf_dtype)

                # Making a loop over the sites with the 2DRNN
        num_up = tf.zeros(num_samples, dtype=self.tf_dtype)
        num_generated_spins = 0
        for ny in range(self.Ny):

            if ny % 2 == 0:
                for nx in range(self.Nx):  # left to right

                    neighbor_inputs = [inputs[f"{nx - 1}{ny}"], inputs[f"{nx}{ny - 1}"]]
                    neighbor_states = [rnn_states[f"{nx - 1}{ny}"], rnn_states[f"{nx}{ny - 1}"]]

                    rnn_output, rnn_states[f"{nx}{ny}"] = self.rnn(neighbor_inputs, neighbor_states)
                    output_ampl = self.dense(rnn_output)
                    output_ampl_softmax = tf.keras.activations.softmax(output_ampl)

                    if self.h_symmetries:
                        output_ampl_softmax = self.mag_normalization(output_ampl_softmax, num_up, num_generated_spins)

                    output_ampl_softmax = tf.clip_by_value(output_ampl_softmax, self.log_cutoff, 1.0)

                    sample_temp = tf.reshape(tf.random.categorical(tf.math.log(output_ampl_softmax), num_samples=1),
                                             [-1, ])

                    inputs[f"{nx}{ny}"] = tf.one_hot(sample_temp, depth=self.local_hilbert_space, dtype=self.tf_dtype)
                    samples[nx][ny] = sample_temp

                    num_generated_spins += 1
                    num_up = tf.add(num_up, tf.cast(sample_temp, self.tf_dtype))

            if ny % 2 == 1:
                for nx in range(self.Nx - 1, -1, -1):  # right to left

                    neighbor_inputs = (inputs[f"{nx + 1}{ny}"], inputs[f"{nx}{ny - 1}"])
                    neighbor_states = (rnn_states[f"{nx + 1}{ny}"], rnn_states[f"{nx}{ny - 1}"])

                    rnn_output, rnn_states[f"{nx}{ny}"] = self.rnn(neighbor_inputs, neighbor_states)
                    output_ampl = self.dense(rnn_output)
                    output_ampl_softmax = tf.keras.activations.softmax(output_ampl)

                    if self.h_symmetries:
                        output_ampl_softmax = self.mag_normalization(output_ampl_softmax, num_up, num_generated_spins)

                    output_ampl_softmax = tf.clip_by_value(output_ampl_softmax, self.log_cutoff, 1.0)
                    sample_temp = tf.reshape(tf.random.categorical(tf.math.log(output_ampl_softmax), num_samples=1),
                                             [-1, ])

                    inputs[f"{nx}{ny}"] = tf.one_hot(sample_temp, depth=self.local_hilbert_space, dtype=self.tf_dtype)
                    samples[nx][ny] = sample_temp

                    num_generated_spins += 1
                    num_up = tf.add(num_up, tf.cast(sample_temp, self.tf_dtype))

        samples = tf.transpose(tf.stack(values=samples, axis=0), perm=[2, 0, 1])  # [num_samples, Ny, Nx]

        full_samples = tf.reshape(samples, (-1, self.Nx * self.Ny))
        full_samples_long = tf.cast(full_samples, dtype=self.tf_dtype)

        return full_samples_long

    def log_probsamps(self, samples, symmetrize: bool, parity: bool):
        """
        calculate the log-probabilities of ```samples``
        ------------------------------------------------------------------------
        Parameters:

        samples:         tf.Tensor
                         a tf.placeholder of shape (number of samples, Nx * Ny)
                         containing the input samples in integer encoding
        symmetrize:      bool
                         a boolean that tells us whether to symmetrize the input samples or not

        ------------------------------------------------------------------------
        Returns:
        log-probs        tf.Tensor of shape (number of samples,)
                         the log-probability of each sample
        log-amps         tf.Tensor of shape (number of samples,)
                         the complex log-amplitudes of each sample
        """

        num_samples = samples.shape[0]
        samples = tf.cast(samples, dtype=tf.int32)
        if symmetrize:
            samples, num_tot_symmetries = self.apply_symmetries(samples, parity)
            samples = tf.reshape(samples, (num_tot_symmetries * num_samples, self.Ny, self.Nx))
        else:
            samples = tf.reshape(samples, (num_samples, self.Ny, self.Nx))
            num_tot_symmetries = 1

        samples_transpose = tf.transpose(samples, perm=[1, 2, 0])
        rnn_states = {}
        inputs = {}
        for ny in range(-2, self.Ny):  # Loop over the number of sites
            for nx in range(-2, self.Nx + 2):
                rnn_states[f"{nx}{ny}"] = self.rnn.get_initial_state(batch_size=num_tot_symmetries * num_samples, dtype=self.tf_dtype)
                inputs[f"{nx}{ny}"] = tf.zeros((num_tot_symmetries * num_samples, self.local_hilbert_space),
                                               dtype=self.tf_dtype)

        probs = [[[] for nx in range(self.Nx)] for ny in range(self.Ny)]
        phases = [[[] for nx in range(self.Nx)] for ny in range(self.Ny)]

        # Making a loop over the sites with the 2DRNN
        num_up = tf.zeros(num_samples * num_tot_symmetries, dtype=self.tf_dtype)
        num_generated_spins = 0
        for ny in range(self.Ny):

            if ny % 2 == 0:

                for nx in range(self.Nx):  # left to right
                    neighbor_inputs = (inputs[f"{nx - 1}{ny}"], inputs[f"{nx}{ny - 1}"])
                    neighbor_states = (rnn_states[f"{nx - 1}{ny}"], rnn_states[f"{nx}{ny - 1}"])

                    rnn_output, rnn_states[f"{nx}{ny}"] = self.rnn(neighbor_inputs, neighbor_states)
                    output_ampl = self.dense(rnn_output)
                    if self.use_complex:
                        output_phase = self.dense_phase(rnn_output)
                    output_ampl_softmax = tf.keras.activations.softmax(output_ampl)
                    if self.h_symmetries:
                        output_ampl_softmax = self.mag_normalization(output_ampl_softmax, num_up, num_generated_spins)

                    sample_temp = samples_transpose[nx, ny]
                    inputs[f"{nx}{ny}"] = tf.cast(tf.one_hot(
                        sample_temp, self.local_hilbert_space, axis=-1), dtype=self.tf_dtype)

                    num_generated_spins += 1
                    num_up = tf.add(num_up, tf.cast(sample_temp, self.tf_dtype))

                    probs[nx][ny] = tf.clip_by_value(output_ampl_softmax, self.log_cutoff, 1.0)
                    if self.use_complex:
                        output_phase_ss = self.softsign(output_phase)
                        phases[nx][ny] = output_phase_ss

            if ny % 2 == 1:

                for nx in range(self.Nx - 1, -1, -1):  # right to left

                    neighbor_inputs = (inputs[f"{nx + 1}{ny}"], inputs[f"{nx}{ny - 1}"])
                    neighbor_states = (rnn_states[f"{nx + 1}{ny}"], rnn_states[f"{nx}{ny - 1}"])

                    rnn_output, rnn_states[f"{nx}{ny}"] = self.rnn(neighbor_inputs, neighbor_states)
                    output_ampl = self.dense(rnn_output)
                    if self.use_complex:
                        output_phase = self.dense_phase(rnn_output)
                    output_ampl_softmax = tf.keras.activations.softmax(output_ampl)
                    if self.h_symmetries:
                        output_ampl_softmax = self.mag_normalization(output_ampl_softmax, num_up, num_generated_spins)

                    sample_temp = samples_transpose[nx, ny]
                    inputs[f"{nx}{ny}"] = tf.cast(tf.one_hot(
                        sample_temp, self.local_hilbert_space, axis=-1), dtype=self.tf_dtype)

                    num_generated_spins += 1
                    num_up = tf.add(num_up, tf.cast(sample_temp, self.tf_dtype))

                    probs[nx][ny] = tf.clip_by_value(output_ampl_softmax, self.log_cutoff, 1.0)
                    if self.use_complex:
                        output_phase_ss = self.softsign(output_phase)
                        phases[nx][ny] = output_phase_ss

        one_hot_samples = tf.transpose(tf.one_hot(tf.cast(
            samples_transpose, dtype=tf.int32), depth=self.local_hilbert_space, dtype=self.tf_dtype), perm=[2, 0, 1, 3])
        probs = tf.transpose(tf.stack(values=probs, axis=0), perm=[2, 0, 1, 3])
        log_probs = tf.reduce_sum(tf.reduce_sum(tf.math.log(tf.reduce_sum(
            tf.multiply(probs, one_hot_samples), axis=3)), axis=2), axis=1)

        if self.use_complex:
            phases = tf.transpose(tf.stack(values=phases, axis=0), perm=[2, 0, 1, 3])
            total_phases = tf.cast(tf.reduce_sum(tf.reduce_sum(tf.reduce_sum(
                tf.multiply(phases, one_hot_samples), axis=3), axis=2), axis=1), dtype=self.tf_dtype)
        else:
            total_phases = tf.zeros_like(log_probs)
        log_amplitudes = tf.complex(0.5 * log_probs, total_phases)

        if symmetrize:
            log_probs, log_amplitudes = self.average_symmetries(log_probs, total_phases, num_tot_symmetries,
                                                                num_samples)

        return log_probs, log_amplitudes


class periodic_cMDRNNWavefunction(RNNWavefunction):
    def __init__(self,
                 systemsize_x: int, systemsize_y: int,
                 units: int, local_hilbert_space: int = 2,
                 cell=MDPeriodic,
                 use_complex=False,
                 h_symmetries=True,
                 seed=111,
                 kernel_initializer='glorot_uniform',
                 factorial_reset_alpha=0.0,
                 tf_dtype=tf.float32):

        """
        systemsize_x, systemsize_y:  integers
                     number of sites in x, y directions of SQUARE lattice
        num_units:   integer
                     length of hidden vector, controls number of parameters
        local_hilbert_space: integer
                     size of the local hilbet space of sites on SQUARE lattice
                     (related to the number of spins per RNN cell, which
                     is related to the true lattice of interest)
        cell:        a tensorflow RNN cell
        seed:        pseudo-random number generator
        h_symmetries: bool
                     determines whether HAMILTONIAN symmetries are
                     enforced during the sampling step
                     strictly enforced by enforcing zero magnetization
        l_symmetries: bool
                     determines whether LATTICE symmetries are applied
                     enforced in a data-augmentation way
        lattice: string
                     the lattice of the underlying system
                     determines which lattice symmetries to apply
        kernel_initializer: string
                     indicates how the model's weights are initialized
        tf_dtype: tensorflow data type class
        """

        self.Nx = systemsize_x
        self.Ny = systemsize_y

        super().__init__(local_hilbert_space, self.Nx * self.Ny, 'periodic', tf_dtype)

        self.use_complex = use_complex
        self.h_symmetries = h_symmetries
        self.log_cutoff = 1e-10

        random.seed(seed)  # `python` built-in pseudo-random generator
        np.random.seed(seed)  # numpy pseudo-random generator
        tf.random.set_seed(seed)  # tensorflow pseudo-random generator

        factorial_cell = issubclass(cell, MDFactorialDirectGRU)
        seeded_experimental_cell = issubclass(
            cell,
            (MDStandardGRU, MDDirectDirectionalGRU),
        )
        if factorial_cell:
            self.rnn = cell(
                num_units=units,
                local_hilbert_size=local_hilbert_space,
                reset_alpha=factorial_reset_alpha,
                seed=seed,
                name=f"RNN",
                dtype=self.tf_dtype,
            )
            amplitude_initializer = tf.keras.initializers.Zeros()
            phase_initializer = tf.keras.initializers.Zeros()
        elif seeded_experimental_cell:
            self.rnn = cell(
                num_units=units,
                local_hilbert_size=local_hilbert_space,
                seed=seed,
                name=f"RNN",
                dtype=self.tf_dtype,
            )
            amplitude_initializer = tf.keras.initializers.GlorotUniform(seed=seed + 500)
            phase_initializer = tf.keras.initializers.GlorotUniform(seed=seed + 501)
        else:
            self.rnn = cell(
                num_units=units,
                local_hilbert_size=local_hilbert_space,
                name=f"RNN",
                dtype=self.tf_dtype,
            )
            amplitude_initializer = kernel_initializer
            phase_initializer = kernel_initializer
        self.dense = tf.keras.layers.Dense(
            local_hilbert_space,
            name=f'RNNWF_dense',
            dtype=self.tf_dtype,
            kernel_initializer=amplitude_initializer,
        )
        if self.use_complex:
            self.dense_phase = tf.keras.layers.Dense(
                local_hilbert_space,
                name=f'RNNWF_dense_phase',
                dtype=self.tf_dtype,
                kernel_initializer=phase_initializer,
            )

    def load_factorial_initialization(self, path, initialization_mode):
        data = np.load(path)
        self.rnn.Wcandidate.assign(data["cell_W"])
        self.rnn.bcandidate.assign(data["cell_b"])
        if initialization_mode == "moss_tied":
            self.rnn.Wupdate.assign(data["cell_Wg"])
            self.rnn.bupdate.assign(data["cell_bg"])
        elif initialization_mode == "independent":
            self.rnn.Wupdate.assign(data["independent_update_kernel"])
            self.rnn.bupdate.assign(data["independent_update_bias"])
        else:
            raise ValueError(f"unknown initialization mode {initialization_mode}")
        self.rnn.Wreset.assign(data["reset_kernel"])
        self.rnn.breset.assign(data["reset_bias"])
        self.rnn.Wmerge.assign(data["cell_Wmerge"])
        self.dense.kernel.assign(data["amplitude_kernel"])
        self.dense.bias.assign(data["amplitude_bias"])
        self.dense_phase.kernel.assign(data["phase_kernel"])
        self.dense_phase.bias.assign(data["phase_bias"])

    def load_initialization_package_sequence(self, path, package_stage):
        data = np.load(path)
        if package_stage < 3:
            self.rnn.Wcandidate.assign(data["cell_W"])
            self.rnn.bcandidate.assign(data["cell_b"])
        else:
            self.rnn.Wcandidate.assign(data["independent_candidate_kernel"])
            self.rnn.bcandidate.assign(data["independent_candidate_bias"])
        self.rnn.Wupdate.assign(data["independent_update_kernel"])
        self.rnn.bupdate.assign(data["independent_update_bias"])
        self.rnn.Wreset.assign(data["reset_kernel"])
        self.rnn.breset.assign(data["reset_bias"])
        if package_stage < 2:
            self.rnn.Wmerge.assign(data["cell_Wmerge"])
        else:
            self.rnn.Wmerge.assign(data["independent_merge_kernel"])
        if package_stage < 1:
            self.dense.kernel.assign(data["amplitude_kernel"])
            self.dense.bias.assign(data["amplitude_bias"])
            self.dense_phase.kernel.assign(data["phase_kernel"])
            self.dense_phase.bias.assign(data["phase_bias"])
        else:
            self.dense.kernel.assign(data["independent_amplitude_kernel"])
            self.dense.bias.assign(data["independent_amplitude_bias"])
            self.dense_phase.kernel.assign(data["independent_phase_kernel"])
            self.dense_phase.bias.assign(data["independent_phase_bias"])

    def sample(self, num_samples):

        """
            generate samples from the probability distribution parametrized by a recurrent network
            ------------------------------------------------------------------------
            num_samples:     int
                             number of samples to be produced

            ------------------------------------------------------------------------
            Returns:        samples
                            tf.Tensor of shape (num_samples, Nx * Ny * num_spins_per_cell)
        """

        samples = [[[] for nx in range(self.Nx)] for ny in range(self.Ny)]

        rnn_states = {}
        inputs = {}
        for ny in range(-2, self.Ny):
            for nx in range(-2, self.Nx + 2):
                rnn_states[f"{nx}{ny}"] = self.rnn.get_initial_state(batch_size=num_samples, dtype=self.tf_dtype)
                inputs[f"{nx}{ny}"] = tf.zeros((num_samples, self.local_hilbert_space),
                                               dtype=self.tf_dtype)

        # Making a loop over the sites with the 2DRNN
        num_up = tf.zeros(num_samples, dtype=self.tf_dtype)
        num_generated_spins = 0
        for ny in range(self.Ny):
            if ny % 2 == 0:
                for nx in range(self.Nx):  # left to right
                    neighbor_inputs = (inputs[f"{nx - 1}{ny}"], inputs[f"{nx}{ny - 1}"],
                                       inputs[f"{(nx + 1) % self.Nx}{ny}"], inputs[f"{nx}{(ny + 1) % self.Ny}"])
                    neighbor_states = (rnn_states[f"{nx - 1}{ny}"], rnn_states[f"{nx}{ny - 1}"],
                                       rnn_states[f"{(nx + 1) % self.Nx}{ny}"], rnn_states[f"{nx}{(ny + 1) % self.Ny}"])

                    rnn_output, rnn_states[f"{nx}{ny}"] = self.rnn(neighbor_inputs, neighbor_states)
                    output_ampl = self.dense(rnn_output)
                    output_ampl_softmax = tf.keras.activations.softmax(
                        output_ampl)  # (num_samples, local_Hilbert_space)

                    if self.h_symmetries:
                        output_ampl_softmax = self.mag_normalization(output_ampl_softmax, num_up, num_generated_spins)

                    output_ampl_softmax = tf.clip_by_value(output_ampl_softmax, self.log_cutoff, 1.0)
                    sample_temp = tf.reshape(tf.random.categorical(tf.math.log(output_ampl_softmax), num_samples=1),
                                             [-1, ])  # (num_samples, )
                    sample_temp_one_hot = tf.one_hot(sample_temp, depth=self.local_hilbert_space,
                                                     dtype=self.tf_dtype)  # (num_samples, local_hilbert_space)
                    num_generated_spins += 1
                    num_up = tf.add(num_up, tf.cast(sample_temp, self.tf_dtype))
                    sample_temp = tf.expand_dims(sample_temp, axis=-1)

                    inputs[f"{nx}{ny}"] = sample_temp_one_hot  # (num_samples, local_hilbert_space)
                    samples[nx][ny] = sample_temp  # (num_samples, num_spins_per_cell)

            if ny % 2 == 1:
                for nx in range(self.Nx - 1, -1, -1):  # right to left
                    neighbor_inputs = [inputs[f"{nx + 1}{ny}"], inputs[f"{nx}{ny - 1}"],
                                       inputs[f"{(nx - 1) % self.Nx}{ny}"], inputs[f"{nx}{(ny + 1) % self.Ny}"]]
                    neighbor_states = [rnn_states[f"{nx + 1}{ny}"], rnn_states[f"{nx}{ny - 1}"],
                                       rnn_states[f"{(nx - 1) % self.Nx}{ny}"], rnn_states[f"{nx}{(ny + 1) % self.Ny}"]]

                    rnn_output, rnn_states[f"{nx}{ny}"] = self.rnn(neighbor_inputs, neighbor_states)
                    output_ampl = self.dense(rnn_output)
                    output_ampl_softmax = tf.keras.activations.softmax(
                        output_ampl)  # (num_samples, local_Hilbert_space)

                    if self.h_symmetries:
                        output_ampl_softmax = self.mag_normalization(output_ampl_softmax, num_up, num_generated_spins)

                    output_ampl_softmax = tf.clip_by_value(output_ampl_softmax, self.log_cutoff, 1.0)

                    sample_temp = tf.reshape(tf.random.categorical(tf.math.log(output_ampl_softmax), num_samples=1),
                                             [-1, ])  # (num_samples, )
                    sample_temp_one_hot = tf.one_hot(sample_temp, depth=self.local_hilbert_space,
                                                     dtype=self.tf_dtype)  # (num_samples, local_hilbert_space)

                    num_generated_spins += 1
                    num_up = tf.add(num_up, tf.cast(sample_temp, self.tf_dtype))
                    sample_temp = tf.expand_dims(sample_temp, axis=-1)

                    inputs[f"{nx}{ny}"] = sample_temp_one_hot  # (num_samples, local_hilbert_space)
                    samples[nx][ny] = sample_temp  # (num_samples, num_spins_per_cell)

        samples = tf.transpose(tf.stack(values=samples, axis=0), perm=[2, 0, 1, 3])

        flat_samples = tf.cast(tf.reshape(samples, (-1, self.Nx * self.Ny)), dtype=self.tf_dtype)

        return flat_samples

    def log_probsamps(self, samples, symmetrize: bool, parity: bool):
        """
        calculate the log-probabilities of input samples
        ------------------------------------------------------------------------
        Parameters:

        samples:         tf.tensor
                         A tf.Tensor of shape (num_samples , Nx, Ny, 1)
                         containing the input samples in integer encoding of the sample
        symmetrize:      bool
                         a boolean that tells us whether to apply lattice symmetries on
                         the input samples or not

        ------------------------------------------------------------------------
        Returns:
        log-probs        tf.Tensor of shape (number of samples,)
                         the log-probability of each sample
        log-amps         tf.Tensor of shape (number of samples,)
                         the complex log-amplitudes of each sample
        """
        num_samples = samples.shape[0]
        samples = tf.cast(samples, dtype=tf.int32)
        if symmetrize:
            samples, num_tot_symmetries = self.apply_symmetries(samples, parity)
            samples = tf.reshape(samples, (num_tot_symmetries * num_samples, self.Ny, self.Nx))
        else:
            samples = tf.reshape(samples, (num_samples, self.Ny, self.Nx))
            num_tot_symmetries = 1
        samples_transpose = tf.transpose(samples, perm=[1, 2, 0])
        rnn_states = {}
        inputs = {}
        for ny in range(-2, self.Ny):
            for nx in range(-2, self.Nx + 2):
                rnn_states[f"{nx}{ny}"] = self.rnn.get_initial_state(batch_size=num_tot_symmetries * num_samples, dtype=self.tf_dtype)
                inputs[f"{nx}{ny}"] = tf.zeros((num_tot_symmetries * num_samples, self.local_hilbert_space),
                                               dtype=self.tf_dtype)

        probs = [[[] for nx in range(self.Nx)] for ny in range(self.Ny)]
        phases = [[[] for nx in range(self.Nx)] for ny in range(self.Ny)]

        # Making a loop over the sites with the 2DRNN
        num_up = tf.zeros(num_samples * num_tot_symmetries, dtype=self.tf_dtype)
        num_generated_spins = 0
        for ny in range(self.Ny):
            if ny % 2 == 0:
                for nx in range(self.Nx):  # left to right

                    neighbor_inputs = [inputs[f"{nx - 1}{ny}"], inputs[f"{nx}{ny - 1}"],
                                       inputs[f"{(nx + 1) % self.Nx}{ny}"], inputs[f"{nx}{(ny + 1) % self.Ny}"]]
                    neighbor_states = [rnn_states[f"{nx - 1}{ny}"], rnn_states[f"{nx}{ny - 1}"],
                                       rnn_states[f"{(nx + 1) % self.Nx}{ny}"], rnn_states[f"{nx}{(ny + 1) % self.Ny}"]]

                    rnn_output, rnn_states[f"{nx}{ny}"] = self.rnn(neighbor_inputs, neighbor_states)
                    output_ampl = self.dense(rnn_output)
                    if self.use_complex:
                        output_phase = self.dense_phase(rnn_output)
                    output_ampl_softmax = tf.keras.activations.softmax(output_ampl)
                    if self.h_symmetries:
                        output_ampl_softmax = self.mag_normalization(output_ampl_softmax, num_up, num_generated_spins)

                    sample_temp = samples_transpose[nx, ny]
                    inputs[f"{nx}{ny}"] = tf.cast(tf.one_hot(
                        sample_temp, self.local_hilbert_space, axis=-1), dtype=self.tf_dtype)

                    num_generated_spins += 1
                    num_up = tf.add(num_up, tf.cast(sample_temp, self.tf_dtype))

                    probs[nx][ny] = tf.clip_by_value(output_ampl_softmax, self.log_cutoff, 1.0)
                    if self.use_complex:
                        output_phase_ss = self.softsign(output_phase)
                        phases[nx][ny] = output_phase_ss

            if ny % 2 == 1:
                for nx in range(self.Nx - 1, -1, -1):  # right to left

                    neighbor_inputs = [inputs[f"{nx + 1}{ny}"], inputs[f"{nx}{ny - 1}"],
                                       inputs[f"{(nx - 1) % self.Nx}{ny}"], inputs[f"{nx}{(ny + 1) % self.Ny}"]]
                    neighbor_states = [rnn_states[f"{nx + 1}{ny}"], rnn_states[f"{nx}{ny - 1}"],
                                       rnn_states[f"{(nx - 1) % self.Nx}{ny}"], rnn_states[f"{nx}{(ny + 1) % self.Ny}"]]

                    rnn_output, rnn_states[f"{nx}{ny}"] = self.rnn(neighbor_inputs, neighbor_states)
                    output_ampl = self.dense(rnn_output)
                    if self.use_complex:
                        output_phase = self.dense_phase(rnn_output)
                    output_ampl_softmax = tf.keras.activations.softmax(output_ampl)
                    if self.h_symmetries:
                        output_ampl_softmax = self.mag_normalization(output_ampl_softmax, num_up, num_generated_spins)

                    sample_temp = samples_transpose[nx, ny]
                    inputs[f"{nx}{ny}"] = tf.cast(tf.one_hot(
                        sample_temp, self.local_hilbert_space, axis=-1), dtype=self.tf_dtype)

                    num_generated_spins += 1
                    num_up = tf.add(num_up, tf.cast(sample_temp, self.tf_dtype))

                    probs[nx][ny] = tf.clip_by_value(output_ampl_softmax, self.log_cutoff, 1.0)
                    if self.use_complex:
                        output_phase_ss = self.softsign(output_phase)
                        phases[nx][ny] = output_phase_ss

        one_hot_samples = tf.transpose(tf.one_hot(tf.cast(
            samples_transpose, dtype=tf.int32), depth=self.local_hilbert_space, dtype=self.tf_dtype), perm=[2, 0, 1, 3])

        probs = tf.transpose(tf.stack(values=probs, axis=0), perm=[2, 0, 1, 3])
        log_probs = tf.reduce_sum(tf.reduce_sum(tf.math.log(tf.reduce_sum(
            tf.multiply(probs, one_hot_samples), axis=3)), axis=2), axis=1)
        if self.use_complex:
            phases = tf.transpose(tf.stack(values=phases, axis=0), perm=[2, 0, 1, 3])
            total_phases = tf.cast(tf.reduce_sum(tf.reduce_sum(tf.reduce_sum(
                tf.multiply(phases, one_hot_samples), axis=3), axis=2), axis=1), dtype=self.tf_dtype)
        else:
            total_phases = tf.zeros_like(log_probs)
        log_amplitudes = tf.complex(0.5 * log_probs, total_phases)

        if symmetrize:
            log_probs, log_amplitudes = self.average_symmetries(log_probs, total_phases, num_tot_symmetries,
                                                                num_samples)
        return log_probs, log_amplitudes


if __name__ == '__main__':

    print("Test normalization")


    def tf_integer_to_binary(integer, bitsize: int, axis=1):
        return tf.reverse(tf.math.mod(tf.bitwise.right_shift(tf.expand_dims(integer, 1), tf.range(bitsize)), 2), [axis])


    Lx = 4
    Ly = 4
    Nspins = Lx * Ly
    tf_dtype = tf.float32
    indices = tf.range(0, 2 ** Nspins)
    all_states = tf.cast(tf_integer_to_binary(indices, Nspins), dtype=tf_dtype)
    nh = 10
    bc = 'periodic'

    if bc == 'periodic':
        cell = get_rnn_cell('MDPeriodic')
        rnn = periodic_cMDRNNWavefunction(Lx, Ly, nh)
    else:  # 'open'
        cell = get_rnn_cell('MDGRU')
        rnn = cMDRNNWavefunction(Lx, Ly, nh)

    log_p, log_amp = rnn.log_probsamps(all_states, symmetrize=False, parity=False)
    print(tf.reduce_sum(tf.math.exp(log_p)))
    print(tf.norm(tf.math.exp(log_amp)))
