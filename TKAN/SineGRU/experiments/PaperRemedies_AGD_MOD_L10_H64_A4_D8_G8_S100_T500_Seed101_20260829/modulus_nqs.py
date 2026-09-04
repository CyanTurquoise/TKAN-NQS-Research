"""Square-modulus probability output for the periodic SineGRU NQS."""

import tensorflow as tf

from SineGRU import PeriodicSineGRUNQS


class ModulusPeriodicSineGRUNQS(PeriodicSineGRUNQS):
    """Replace only final probability softmax with square-modulus normalization."""

    def modulus_probabilities(self, raw_outputs):
        squared = tf.square(raw_outputs)
        return squared / tf.reduce_sum(squared, axis=-1, keepdims=True)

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
                probabilities = self.modulus_probabilities(self.dense(hidden))
                if self.h_symmetries:
                    probabilities = self._mag_normalization(
                        probabilities,
                        num_up,
                        num_generated_spins,
                    )
                spin = tf.reshape(
                    tf.random.categorical(tf.math.log(probabilities), 1),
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
                probabilities = self.modulus_probabilities(self.dense(hidden))
                if self.h_symmetries:
                    probabilities = self._mag_normalization(
                        probabilities,
                        num_up,
                        num_generated_spins,
                    )
                spin = spin_grid[:, x, y]
                log_probabilities += tf.math.log(
                    tf.gather(
                        probabilities,
                        spin,
                        axis=1,
                        batch_dims=1,
                    )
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
