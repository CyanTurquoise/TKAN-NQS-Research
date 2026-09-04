"""Minimal variational Monte Carlo training loop."""

import time

import numpy as np
import tensorflow as tf


def make_train_step(
    model,
    hamiltonian,
    optimizer,
    samples_per_step=100,
    energy_sample_chunk=2,
):
    @tf.function
    def train_step():
        samples = model.sample(samples_per_step)
        with tf.GradientTape() as tape:
            log_probabilities, log_amplitudes = model.log_probsamps(samples)
            energies = []
            for start in range(0, samples_per_step, energy_sample_chunk):
                stop = min(start + energy_sample_chunk, samples_per_step)
                energies.append(
                    hamiltonian(
                        model,
                        samples[start:stop],
                        log_amplitudes[start:stop],
                    )
                )
            local_energies = tf.stop_gradient(tf.concat(energies, axis=0))
            centered_energies = local_energies - tf.reduce_mean(local_energies)
            loss = 2.0 * tf.math.real(
                tf.reduce_mean(tf.math.conj(log_amplitudes) * centered_energies)
            )

        gradients = tape.gradient(loss, model.trainable_variables)
        gradients = [tf.clip_by_value(gradient, -10.0, 10.0) for gradient in gradients]
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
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


def train_steps(
    model,
    hamiltonian,
    optimizer,
    steps,
    samples_per_step=100,
    energy_sample_chunk=2,
    first_step=0,
    learning_rate=None,
    print_every=100,
):
    train_step = make_train_step(
        model,
        hamiltonian,
        optimizer,
        samples_per_step,
        energy_sample_chunk,
    )
    rows = []
    for offset in range(steps):
        step = first_step + offset + 1
        if learning_rate is not None:
            optimizer.learning_rate.assign(learning_rate(step - 1))
        started = time.time()
        loss, mean_energy, std_energy, imaginary_energy, mean_log_probability = train_step()
        row = {
            "step": step,
            "energy_per_site": float(mean_energy.numpy()) / model.num_spins,
            "energy_std_per_site": float(std_energy.numpy()) / model.num_spins,
            "energy_imaginary_per_site": float(imaginary_energy.numpy()) / model.num_spins,
            "loss": float(loss.numpy()),
            "mean_log_probability": float(mean_log_probability.numpy()),
            "learning_rate": float(optimizer.learning_rate.numpy()),
            "step_seconds": time.time() - started,
        }
        rows.append(row)
        if print_every and (step == 1 or step % print_every == 0):
            print(
                f"step={step} E/site={row['energy_per_site']:.8f} "
                f"Im(E)/site={row['energy_imaginary_per_site']:.3e} "
                f"loss={row['loss']:.6f} seconds={row['step_seconds']:.3f}",
                flush=True,
            )
    return rows


def best_energy(rows):
    return float(np.min([row["energy_per_site"] for row in rows]))
