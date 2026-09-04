"""VMC energy with physics-informed variance and coupling-gradient residuals."""

import time

import numpy as np
import tensorflow as tf


def segment_mean(values, condition_id, num_conditions):
    sums = tf.math.unsorted_segment_sum(values, condition_id, num_conditions)
    counts = tf.math.unsorted_segment_sum(
        tf.ones_like(condition_id, tf.float32),
        condition_id,
        num_conditions,
    )
    return sums / tf.cast(counts, values.dtype)


def complex_abs_square(values):
    return tf.math.real(tf.math.conj(values) * values)


def residual_surrogate(element_loss, log_probabilities, condition_id, num_conditions):
    group_loss = segment_mean(element_loss, condition_id, num_conditions)
    group_log_probability = tf.math.unsorted_segment_sum(
        log_probabilities,
        condition_id,
        num_conditions,
    )
    path_loss = tf.reduce_mean(group_loss)
    score_loss = tf.reduce_mean(
        tf.stop_gradient(group_loss) * group_log_probability
    )
    return path_loss + score_loss, group_loss


def chunked_estimator(
    estimator,
    model,
    samples,
    couplings,
    log_amplitudes,
    sample_chunk,
):
    total_samples = tf.shape(samples)[0]
    sample_chunk = tf.cast(sample_chunk, tf.int32)
    num_chunks = tf.math.floordiv(
        total_samples + sample_chunk - 1,
        sample_chunk,
    )
    chunks = tf.TensorArray(
        dtype=log_amplitudes.dtype,
        size=num_chunks,
        infer_shape=False,
        element_shape=tf.TensorShape([None]),
    )

    def condition(start, index, chunks):
        del index, chunks
        return start < total_samples

    def body(start, index, chunks):
        stop = tf.minimum(start + sample_chunk, total_samples)
        values = estimator(
            model,
            samples[start:stop],
            couplings[start:stop],
            log_amplitudes[start:stop],
        )
        return stop, index + 1, chunks.write(index, values)

    _, _, chunks = tf.while_loop(
        condition,
        body,
        (
            tf.constant(0, tf.int32),
            tf.constant(0, tf.int32),
            chunks,
        ),
        parallel_iterations=1,
    )
    values = chunks.concat()
    values.set_shape(log_amplitudes.shape)
    return values


def make_train_step(
    model,
    hamiltonian,
    optimizer,
    g_unique,
    samples_per_step=100,
    energy_sample_chunk=2,
    variance_weight=0.01,
    gradient_weight=0.001,
):
    g_unique = tf.reshape(tf.cast(g_unique, tf.float32), (-1, 1))
    num_conditions = int(g_unique.shape[0])
    samples_per_condition = samples_per_step // num_conditions

    @tf.function
    def train_step():
        samples, couplings, condition_id = model.sample_conditions(
            g_unique,
            samples_per_condition,
        )

        with tf.GradientTape() as parameter_tape:
            with tf.GradientTape(
                persistent=True,
                watch_accessed_variables=False,
            ) as coupling_tape:
                coupling_tape.watch(couplings)
                log_probabilities, log_amplitudes = model.log_probsamps(
                    samples,
                    couplings,
                )
                local_energies = chunked_estimator(
                    hamiltonian,
                    model,
                    samples,
                    couplings,
                    log_amplitudes,
                    energy_sample_chunk,
                )
                summed_log_real = tf.reduce_sum(tf.math.real(log_amplitudes))
                summed_log_imaginary = tf.reduce_sum(
                    tf.math.imag(log_amplitudes)
                )
                summed_energy_real = tf.reduce_sum(tf.math.real(local_energies))
                summed_energy_imaginary = tf.reduce_sum(
                    tf.math.imag(local_energies)
                )

            dlog_real = coupling_tape.gradient(
                summed_log_real,
                couplings,
            )[:, 0]
            dlog_imaginary = coupling_tape.gradient(
                summed_log_imaginary,
                couplings,
            )[:, 0]
            denergy_real = coupling_tape.gradient(
                summed_energy_real,
                couplings,
            )[:, 0]
            denergy_imaginary = coupling_tape.gradient(
                summed_energy_imaginary,
                couplings,
            )[:, 0]

            coupling_log_derivative = tf.complex(dlog_real, dlog_imaginary)
            fixed_sample_energy_derivative = tf.complex(
                denergy_real,
                denergy_imaginary,
            )

            mean_energy = segment_mean(
                local_energies,
                condition_id,
                num_conditions,
            )
            centered_energies = local_energies - tf.gather(
                mean_energy,
                condition_id,
            )

            energy_group_surrogate = segment_mean(
                tf.math.conj(log_amplitudes)
                * tf.stop_gradient(centered_energies),
                condition_id,
                num_conditions,
            )
            energy_surrogate = 2.0 * tf.math.real(
                tf.reduce_mean(energy_group_surrogate)
            )

            derivative_local_energies = chunked_estimator(
                hamiltonian.derivative,
                model,
                samples,
                couplings,
                log_amplitudes,
                energy_sample_chunk,
            )
            mean_derivative_operator = segment_mean(
                derivative_local_energies,
                condition_id,
                num_conditions,
            )
            coupling_covariance = segment_mean(
                tf.math.conj(coupling_log_derivative) * centered_energies,
                condition_id,
                num_conditions,
            )
            total_energy_derivative = tf.math.real(mean_derivative_operator) + (
                2.0 * tf.math.real(coupling_covariance)
            )

            energy_residual = centered_energies
            gradient_residual = fixed_sample_energy_derivative - tf.complex(
                tf.gather(total_energy_derivative, condition_id),
                tf.zeros_like(condition_id, tf.float32),
            )
            variance_elements = complex_abs_square(energy_residual)
            gradient_elements = complex_abs_square(gradient_residual)

            variance_surrogate, variance_by_condition = residual_surrogate(
                variance_elements,
                log_probabilities,
                condition_id,
                num_conditions,
            )
            gradient_surrogate, gradient_by_condition = residual_surrogate(
                gradient_elements,
                log_probabilities,
                condition_id,
                num_conditions,
            )
            loss_surrogate = (
                energy_surrogate
                + variance_weight * variance_surrogate
                + gradient_weight * gradient_surrogate
            )

        gradients = parameter_tape.gradient(
            loss_surrogate,
            model.trainable_variables,
        )
        gradient_norm = tf.linalg.global_norm(gradients)
        gradients = [
            tf.clip_by_value(gradient, -10.0, 10.0) for gradient in gradients
        ]
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        return (
            loss_surrogate,
            tf.math.real(mean_energy),
            tf.math.imag(mean_energy),
            variance_by_condition,
            gradient_by_condition,
            total_energy_derivative,
            gradient_norm,
            tf.reduce_mean(log_probabilities),
        )

    return train_step


def train_steps(
    model,
    hamiltonian,
    optimizer,
    g_unique,
    steps,
    samples_per_step=100,
    energy_sample_chunk=2,
    variance_weight=0.01,
    gradient_weight=0.001,
    print_every=1,
):
    g_values = [float(value) for value in np.reshape(g_unique, (-1,))]
    train_step = make_train_step(
        model,
        hamiltonian,
        optimizer,
        g_unique,
        samples_per_step=samples_per_step,
        energy_sample_chunk=energy_sample_chunk,
        variance_weight=variance_weight,
        gradient_weight=gradient_weight,
    )
    rows = []
    for step in range(1, steps + 1):
        started = time.time()
        (
            loss_surrogate,
            mean_energy,
            imaginary_energy,
            variance,
            gradient_residual,
            energy_derivative,
            gradient_norm,
            mean_log_probability,
        ) = train_step()
        row = {
            "step": step,
            "loss_surrogate": float(loss_surrogate.numpy()),
            "mean_energy_per_site": float(tf.reduce_mean(mean_energy).numpy())
            / model.num_spins,
            "mean_variance_per_site": float(tf.reduce_mean(variance).numpy())
            / model.num_spins,
            "mean_gradient_residual_per_site": float(
                tf.reduce_mean(gradient_residual).numpy()
            )
            / model.num_spins,
            "gradient_norm": float(gradient_norm.numpy()),
            "mean_log_probability": float(mean_log_probability.numpy()),
            "step_seconds": time.time() - started,
        }
        for index, coupling in enumerate(g_values):
            label = str(coupling).replace(".", "p")
            row[f"energy_g{label}_per_site"] = (
                float(mean_energy[index].numpy()) / model.num_spins
            )
            row[f"imaginary_energy_g{label}_per_site"] = (
                float(imaginary_energy[index].numpy()) / model.num_spins
            )
            row[f"variance_g{label}_per_site"] = (
                float(variance[index].numpy()) / model.num_spins
            )
            row[f"gradient_residual_g{label}_per_site"] = float(
                gradient_residual[index].numpy()
            ) / model.num_spins
            row[f"denergy_dg_g{label}"] = float(energy_derivative[index].numpy())
        rows.append(row)
        if print_every and (step == 1 or step % print_every == 0):
            print(
                f"step={step} E/site={row['mean_energy_per_site']:.8f} "
                f"variance/site={row['mean_variance_per_site']:.8f} "
                f"gradient_residual/site={row['mean_gradient_residual_per_site']:.8f} "
                f"grad_norm={row['gradient_norm']:.6f} "
                f"seconds={row['step_seconds']:.3f}",
                flush=True,
            )
    return rows
