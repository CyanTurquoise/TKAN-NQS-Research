"""Variational Monte Carlo training shared by every ablation arm."""

import time

import numpy as np
import tensorflow as tf


def make_train_step(model, hamiltonian, optimizer, samples_per_step=100):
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

        gradients = tape.gradient(loss, model.trainable_variables)
        raw_gradient_l2 = tf.linalg.global_norm(gradients)
        gradient_max_abs = tf.reduce_max(
            tf.stack([tf.reduce_max(tf.abs(gradient)) for gradient in gradients])
        )
        clipped_gradients = [
            tf.clip_by_value(gradient, -10.0, 10.0)
            for gradient in gradients
        ]
        clipped_gradient_l2 = tf.linalg.global_norm(clipped_gradients)
        values_before_update = [
            tf.identity(variable) for variable in model.trainable_variables
        ]
        optimizer.apply_gradients(
            zip(clipped_gradients, model.trainable_variables)
        )
        parameter_update_l2 = tf.linalg.global_norm(
            [
                variable - before
                for variable, before in zip(
                    model.trainable_variables,
                    values_before_update,
                )
            ]
        )

        real_energies = tf.math.real(local_energies)
        imaginary_energies = tf.math.imag(local_energies)
        spin_values = 2.0 * samples - 1.0
        return (
            loss,
            tf.reduce_mean(real_energies),
            tf.math.reduce_std(real_energies),
            tf.reduce_mean(imaginary_energies),
            tf.reduce_mean(log_probabilities),
            tf.reduce_mean(tf.abs(tf.math.real(centered_energies))),
            raw_gradient_l2,
            clipped_gradient_l2,
            gradient_max_abs,
            parameter_update_l2,
            tf.reduce_mean(spin_values),
            tf.reduce_mean(tf.abs(tf.reduce_mean(spin_values, axis=1))),
            samples,
        )

    return train_step


def train_steps(
    model,
    hamiltonian,
    optimizer,
    steps,
    samples_per_step,
    report,
):
    train_step = make_train_step(
        model,
        hamiltonian,
        optimizer,
        samples_per_step,
    )
    rows = []
    for step in range(1, steps + 1):
        started = time.perf_counter()
        (
            loss,
            mean_energy,
            std_energy,
            imaginary_energy,
            mean_log_probability,
            mean_abs_centered_energy,
            raw_gradient_l2,
            clipped_gradient_l2,
            gradient_max_abs,
            parameter_update_l2,
            sample_mean_spin,
            sample_mean_abs_magnetization,
            _,
        ) = train_step()
        row = {
            "step": step,
            "energy_per_site": float(mean_energy.numpy()) / model.num_spins,
            "energy_std_per_site": float(std_energy.numpy()) / model.num_spins,
            "energy_imaginary_per_site": (
                float(imaginary_energy.numpy()) / model.num_spins
            ),
            "loss": float(loss.numpy()),
            "mean_log_probability": float(mean_log_probability.numpy()),
            "mean_abs_centered_local_energy_per_site": (
                float(mean_abs_centered_energy.numpy()) / model.num_spins
            ),
            "raw_gradient_l2": float(raw_gradient_l2.numpy()),
            "clipped_gradient_l2": float(clipped_gradient_l2.numpy()),
            "gradient_max_abs": float(gradient_max_abs.numpy()),
            "parameter_update_l2": float(parameter_update_l2.numpy()),
            "sample_mean_spin": float(sample_mean_spin.numpy()),
            "sample_mean_abs_magnetization": float(
                sample_mean_abs_magnetization.numpy()
            ),
            "learning_rate": float(optimizer.learning_rate.numpy()),
            "step_seconds": time.perf_counter() - started,
        }
        rows.append(row)
        report(row)
    return rows


def best_energy(rows):
    return float(np.min([row["energy_per_site"] for row in rows]))
