"""Standard full-batch VMC update without clipping or repair."""

import tensorflow as tf


def unique_count_metrics(samples):
    _, _, counts = tf.raw_ops.UniqueWithCountsV2(
        x=samples,
        axis=tf.constant([0], tf.int32),
    )
    return tf.shape(counts)[0], tf.reduce_max(counts)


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
        unique_count, max_occurrence_count = unique_count_metrics(samples)
        real_energies = tf.math.real(local_energies)
        return (
            loss,
            tf.reduce_mean(real_energies),
            tf.math.reduce_std(real_energies),
            tf.reduce_mean(tf.math.imag(local_energies)),
            tf.reduce_mean(log_probabilities),
            gradient_global_norm,
            unique_count,
            max_occurrence_count,
        )

    return train_step
