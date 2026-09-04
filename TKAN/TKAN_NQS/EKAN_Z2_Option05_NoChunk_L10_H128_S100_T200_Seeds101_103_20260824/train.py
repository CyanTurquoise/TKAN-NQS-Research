"""Matched variational Monte Carlo training for all three experiment arms."""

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
        gradients = [
            tf.clip_by_value(gradient, -10.0, 10.0)
            for gradient in gradients
        ]
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        real_energies = tf.math.real(local_energies)
        imaginary_energies = tf.math.imag(local_energies)
        return (
            loss,
            tf.reduce_mean(real_energies),
            tf.math.reduce_std(real_energies),
            tf.reduce_mean(imaginary_energies),
            tf.reduce_mean(log_probabilities),
            samples,
        )

    return train_step


def train_steps(
    model,
    hamiltonian,
    optimizer,
    steps,
    samples_per_step,
    grid_update_steps,
    update_grids,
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
            samples,
        ) = train_step()
        grid_updated = step in grid_update_steps
        grid_update_seconds = 0.0
        if grid_updated:
            grid_started = time.perf_counter()
            update_grids(samples)
            grid_update_seconds = time.perf_counter() - grid_started
        row = {
            "step": step,
            "energy_per_site": float(mean_energy.numpy()) / model.num_spins,
            "energy_std_per_site": float(std_energy.numpy()) / model.num_spins,
            "energy_imaginary_per_site": (
                float(imaginary_energy.numpy()) / model.num_spins
            ),
            "loss": float(loss.numpy()),
            "mean_log_probability": float(mean_log_probability.numpy()),
            "learning_rate": float(optimizer.learning_rate.numpy()),
            "grid_updated": grid_updated,
            "grid_update_seconds": grid_update_seconds,
            "step_seconds": time.perf_counter() - started,
        }
        rows.append(row)
        report(row)
    return rows


def best_energy(rows):
    return float(np.min([row["energy_per_site"] for row in rows]))
