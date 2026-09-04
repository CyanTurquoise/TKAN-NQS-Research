"""Moss-style autoregressive NQS interface for the factor-sequence backbone."""

import numpy as np
import keras
import tensorflow as tf

from .model import LOCAL_SPIN_DIM, PeriodicFactorSequenceGRU


class PeriodicFactorSequenceNQS(PeriodicFactorSequenceGRU):
    """Factor-isolation GRU with the sampling/scoring contract used by Moss."""

    def __init__(
        self,
        lattice_size,
        arm,
        use_complex=False,
        h_symmetries=True,
        seed=111,
        kernel_initializer="glorot_uniform",
        tf_dtype=tf.float32,
        **kwargs,
    ):
        super().__init__(lattice_size=lattice_size, arm=arm, seed=seed, **kwargs)
        self.Nx = lattice_size
        self.Ny = lattice_size
        self.N_spins = self.num_spins
        self.local_hilbert_space = LOCAL_SPIN_DIM
        self.use_complex = use_complex
        self.h_symmetries = h_symmetries
        self.tf_dtype = tf_dtype
        if self.use_complex:
            self.dense_phase = keras.layers.Dense(
                self.local_hilbert_space,
                name="RNNWF_dense_phase",
                dtype=self.tf_dtype,
                kernel_initializer=kernel_initializer,
            )
            self.dense_phase(tf.zeros((1, self.cell.units), self.tf_dtype))

    @property
    def rnn(self):
        return self.cell

    @property
    def dense(self):
        return self.readout

    def _mag_normalization(self, probabilities, num_up, num_generated_spins):
        num_down = tf.cast(num_generated_spins, self.tf_dtype) - num_up
        half_filling = self.N_spins // 2
        allow_down = num_down < half_filling
        allow_up = num_up < half_filling
        mask = tf.cast(tf.stack((allow_down, allow_up), axis=1), self.tf_dtype)
        probabilities = probabilities * mask
        return probabilities / tf.reduce_sum(probabilities, axis=1, keepdims=True)

    def _phase_values(self, hidden):
        return tf.constant(np.pi, self.tf_dtype) * tf.nn.softsign(
            self.dense_phase(hidden)
        )

    def _symmetry_orbit(self, samples, parity):
        samples = tf.reshape(
            samples,
            (tf.shape(samples)[0], self.lattice_size, self.lattice_size, 1),
        )
        rot90 = tf.image.rot90(samples, k=1)
        rot180 = tf.image.rot90(samples, k=2)
        rot270 = tf.image.rot90(samples, k=3)
        flip_h = tf.image.flip_left_right(samples)
        flip_v = tf.image.flip_up_down(samples)
        flip_d = tf.transpose(samples, perm=(0, 2, 1, 3))
        flip_offd = tf.transpose(rot180, perm=(0, 2, 1, 3))
        orbit = [
            samples,
            rot90,
            rot180,
            rot270,
            flip_h,
            flip_v,
            flip_d,
            flip_offd,
        ]
        if parity:
            orbit += [1 - transformed for transformed in orbit]
        return tf.stack(orbit, axis=0), len(orbit)

    def sample(self, num_samples):
        spin_inputs, hidden_states = self._empty_context(num_samples)
        branch_states = self.cell.initial_branch_states(num_samples)
        samples = [None for _ in range(self.num_spins)]
        num_up = tf.zeros((num_samples,), self.tf_dtype)
        num_generated_spins = 0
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
                logits = self.dense(hidden)
                if self.h_symmetries:
                    probabilities = self._mag_normalization(
                        tf.nn.softmax(logits, axis=1),
                        num_up,
                        num_generated_spins,
                    )
                    sampling_logits = tf.math.log(probabilities)
                else:
                    sampling_logits = logits
                spin = tf.reshape(
                    tf.random.categorical(sampling_logits, 1),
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
        branch_states = self.cell.initial_branch_states(batch_size)
        log_probabilities = tf.zeros((batch_size,), self.tf_dtype)
        total_phases = tf.zeros((batch_size,), self.tf_dtype)
        num_up = tf.zeros((batch_size,), self.tf_dtype)
        num_generated_spins = 0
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
                logits = self.dense(hidden)
                if self.h_symmetries:
                    probabilities = self._mag_normalization(
                        tf.nn.softmax(logits, axis=1),
                        num_up,
                        num_generated_spins,
                    )
                    log_conditionals = tf.math.log(probabilities)
                else:
                    log_conditionals = tf.nn.log_softmax(logits, axis=1)
                spin = spin_grid[:, x, y]
                log_probabilities += tf.gather(
                    log_conditionals,
                    spin,
                    axis=1,
                    batch_dims=1,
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

    def log_probsamps(self, samples, symmetrize: bool, parity: bool):
        num_samples = tf.shape(samples)[0]
        if symmetrize:
            samples, num_symmetries = self._symmetry_orbit(samples, parity)
            samples = tf.reshape(
                samples,
                (num_symmetries * num_samples, self.N_spins),
            )
        else:
            num_symmetries = 1
        log_probabilities, total_phases = self._raw_log_probsamps(samples)
        if symmetrize:
            log_probabilities = tf.reshape(
                log_probabilities,
                (num_symmetries, num_samples),
            )
            log_probabilities = tf.reduce_logsumexp(
                log_probabilities
                - tf.math.log(tf.cast(num_symmetries, self.tf_dtype)),
                axis=0,
            )
            total_phases = tf.reshape(
                total_phases,
                (num_symmetries, num_samples),
            )[0]
        return log_probabilities, tf.complex(
            0.5 * log_probabilities,
            total_phases,
        )
