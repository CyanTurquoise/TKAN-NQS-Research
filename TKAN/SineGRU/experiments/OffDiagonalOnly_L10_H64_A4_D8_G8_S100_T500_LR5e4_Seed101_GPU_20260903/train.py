"""Full-batch VMC update driven only by the off-diagonal local energy."""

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
            diagonal, off_diagonal, total, _, _ = hamiltonian.components(
                model,
                samples,
                log_amplitudes,
            )
            diagonal = tf.stop_gradient(diagonal)
            off_diagonal = tf.stop_gradient(off_diagonal)
            total = tf.stop_gradient(total)
            centered_off_diagonal = off_diagonal - tf.reduce_mean(off_diagonal)
            loss = 2.0 * tf.math.real(
                tf.reduce_mean(
                    tf.math.conj(log_amplitudes) * centered_off_diagonal
                )
            )
        gradients = tape.gradient(loss, variables)
        gradient_global_norm = tf.linalg.global_norm(gradients)
        optimizer.apply_gradients(zip(gradients, variables))
        real_off_diagonal = tf.math.real(off_diagonal)
        return (
            loss,
            tf.reduce_mean(real_off_diagonal),
            tf.math.reduce_std(real_off_diagonal),
            tf.reduce_mean(tf.math.imag(off_diagonal)),
            tf.reduce_mean(diagonal),
            tf.reduce_mean(tf.math.real(total)),
            tf.reduce_mean(tf.math.imag(total)),
            tf.reduce_mean(log_probabilities),
            gradient_global_norm,
        )

    return train_step
