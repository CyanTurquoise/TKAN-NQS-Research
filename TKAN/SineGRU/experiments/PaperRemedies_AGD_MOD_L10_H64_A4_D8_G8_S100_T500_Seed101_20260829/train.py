"""Standard and paper-derived AGD VMC updates."""

import tensorflow as tf


def unique_rows_with_counts(samples):
    unique_samples, inverse, counts = tf.raw_ops.UniqueWithCountsV2(
        x=samples,
        axis=tf.constant([0], tf.int32),
    )
    first_indices = tf.math.unsorted_segment_min(
        tf.range(tf.shape(samples)[0]),
        inverse,
        tf.shape(unique_samples)[0],
    )
    return unique_samples, inverse, counts, first_indices


def agd_temperature(zero_based_step, initial_temperature, decay_steps):
    progress = tf.minimum(
        1.0,
        tf.cast(zero_based_step, tf.float32) / tf.cast(decay_steps, tf.float32),
    )
    return initial_temperature - (initial_temperature - 1.0) * progress


def agd_weights(unique_log_probabilities, temperature):
    return tf.stop_gradient(
        tf.nn.softmax(unique_log_probabilities / temperature)
    )


def make_agd_train_step(
    model,
    hamiltonian,
    optimizer,
    samples_per_step,
    initial_temperature,
    decay_steps,
):
    variables = model.trainable_variables

    @tf.function
    def train_step(zero_based_step):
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
            _, _, counts, first_indices = unique_rows_with_counts(samples)
            unique_log_probabilities = tf.gather(log_probabilities, first_indices)
            unique_log_amplitudes = tf.gather(log_amplitudes, first_indices)
            unique_local_energies = tf.gather(local_energies, first_indices)
            temperature = agd_temperature(
                zero_based_step,
                initial_temperature,
                decay_steps,
            )
            weights = agd_weights(unique_log_probabilities, temperature)
            complex_weights = tf.cast(weights, tf.complex64)
            weighted_baseline = tf.stop_gradient(
                tf.reduce_sum(complex_weights * unique_local_energies)
            )
            loss = 2.0 * tf.math.real(
                tf.reduce_sum(
                    complex_weights
                    * (unique_local_energies - weighted_baseline)
                    * tf.math.conj(unique_log_amplitudes)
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
            temperature,
            tf.shape(counts)[0],
            tf.reduce_max(counts),
            1.0 / tf.reduce_sum(tf.square(weights)),
            tf.reduce_max(weights),
            tf.math.real(weighted_baseline),
        )

    return train_step


def make_standard_train_step(model, hamiltonian, optimizer, samples_per_step):
    variables = model.trainable_variables

    @tf.function
    def train_step(zero_based_step):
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
        _, _, counts, _ = unique_rows_with_counts(samples)
        return (
            loss,
            tf.reduce_mean(real_energies),
            tf.math.reduce_std(real_energies),
            tf.reduce_mean(imaginary_energies),
            tf.reduce_mean(log_probabilities),
            gradient_global_norm,
            tf.constant(1.0, tf.float32),
            tf.shape(counts)[0],
            tf.reduce_max(counts),
            tf.cast(samples_per_step, tf.float32),
            tf.cast(1.0 / samples_per_step, tf.float32),
            tf.reduce_mean(real_energies),
        )

    return train_step
