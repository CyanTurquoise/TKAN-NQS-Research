"""Selected-variable full-batch VMC step for the phase-first schedule."""

import tensorflow as tf


def make_selected_variable_train_step(
    model,
    hamiltonian,
    optimizer,
    trainable_variables,
    samples_per_step=100,
):
    variables = tuple(trainable_variables)

    @tf.function
    def train_step():
        samples = model.sample(samples_per_step)
        with tf.GradientTape() as tape:
            log_probabilities, log_amplitudes = model.log_probsamps(samples)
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
        gradients = [
            tf.clip_by_value(gradient, -10.0, 10.0)
            for gradient in gradients
        ]
        optimizer.apply_gradients(zip(gradients, variables))
        real_energies = tf.math.real(local_energies)
        imaginary_energies = tf.math.imag(local_energies)
        return (
            loss,
            tf.reduce_mean(real_energies),
            tf.math.reduce_std(real_energies),
            tf.reduce_mean(imaginary_energies),
            tf.reduce_mean(log_probabilities),
        )

    return train_step
