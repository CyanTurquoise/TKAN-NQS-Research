"""Condition-resolved evaluation for the coupling-conditioned J1-J2 state."""

import math

import numpy as np
import tensorflow as tf


def evaluate_conditions(
    model,
    hamiltonian,
    g_values,
    num_samples=100,
    sample_chunk=2,
):
    rows = []
    for coupling in g_values:
        count = 0
        total = 0.0 + 0.0j
        total_abs_square = 0.0
        total_real_square = 0.0
        while count < num_samples:
            batch_size = min(sample_chunk, num_samples - count)
            couplings = tf.fill((batch_size, 1), tf.cast(coupling, tf.float32))
            samples = model.sample(couplings)
            _, log_amplitudes = model.log_probsamps(samples, couplings)
            local_energies = hamiltonian(
                model,
                samples,
                couplings,
                log_amplitudes,
            ).numpy()
            count += batch_size
            total += np.sum(local_energies)
            total_abs_square += float(np.sum(np.abs(local_energies) ** 2))
            total_real_square += float(
                np.sum(np.real(local_energies) ** 2)
            )

        mean = total / count
        variance = (
            total_abs_square - count * float(np.abs(mean) ** 2)
        ) / (count - 1)
        standard_deviation = math.sqrt(max(variance, 0.0))
        real_variance = (
            total_real_square - count * float(np.real(mean) ** 2)
        ) / (count - 1)
        real_standard_deviation = math.sqrt(max(real_variance, 0.0))
        rows.append(
            {
                "coupling": float(coupling),
                "samples": count,
                "energy": float(np.real(mean)),
                "energy_imaginary": float(np.imag(mean)),
                "energy_standard_deviation": real_standard_deviation,
                "complex_variance": variance,
                "complex_standard_deviation": standard_deviation,
                "energy_per_site": float(np.real(mean)) / model.num_spins,
                "energy_imaginary_per_site": float(np.imag(mean))
                / model.num_spins,
                "energy_standard_deviation_per_site": real_standard_deviation
                / model.num_spins,
                "complex_variance_per_site": variance / model.num_spins,
                "complex_standard_deviation_per_site": standard_deviation
                / model.num_spins,
                "energy_stderr_per_site": real_standard_deviation
                / math.sqrt(count)
                / model.num_spins,
            }
        )
    return rows
