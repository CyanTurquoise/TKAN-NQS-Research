"""Full-batch variational Monte Carlo update for the SineGRU NQS."""

import tensorflow as tf


def make_train_step(model, hamiltonian, optimizer, samples_per_step):
    variables = model.trainable_variables

    @tf.function
    def train_step():
        samples = model.sample(samples_per_step)
        with tf.GradientTape() as tape:
            log_probabilities, log_amplitudes = model.log_probsamps(
                samples,
                symmetrize=False,
                parity=False,
            )
            local_energies = tf.stop_gradient(
                hamiltonian(model, samples, log_amplitudes)
            )
            centered_energies = local_energies - tf.reduce_mean(local_energies)
            loss = 2.0 * tf.math.real(
                tf.reduce_mean(
                    tf.math.conj(log_amplitudes) * centered_energies
                )
            )
        gradients = tape.gradient(loss, variables)
        gradient_global_norm = tf.linalg.global_norm(gradients)
        optimizer.apply_gradients(zip(gradients, variables))
        real_energies = tf.math.real(local_energies)
        imaginary_energies = tf.math.imag(local_energies)
        return (
            loss,
            tf.reduce_mean(real_energies),
            tf.math.reduce_std(real_energies),
            tf.reduce_mean(imaginary_energies),
            tf.reduce_mean(log_probabilities),
            gradient_global_norm,
        )

    return train_step
