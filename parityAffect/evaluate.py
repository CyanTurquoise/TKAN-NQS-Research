"""Streaming variational-energy evaluation."""

import math

import numpy as np


def evaluate(model, hamiltonian, num_samples=10_000, sample_chunk=20):
    count = 0
    total = 0.0
    total_square = 0.0
    total_imaginary = 0.0

    while count < num_samples:
        batch_size = min(sample_chunk, num_samples - count)
        samples = model.sample(batch_size)
        _, log_amplitudes = model.log_probsamps(samples)
        complex_energies = hamiltonian(model, samples, log_amplitudes).numpy()
        local_energies = np.real(complex_energies)
        count += batch_size
        total += float(np.sum(local_energies))
        total_square += float(np.sum(local_energies * local_energies))
        total_imaginary += float(np.sum(np.imag(complex_energies)))

    mean = total / count
    imaginary_mean = total_imaginary / count
    variance = (total_square - count * mean * mean) / (count - 1)
    std = math.sqrt(max(variance, 0.0))
    return {
        "samples": count,
        "energy": mean,
        "energy_imaginary": imaginary_mean,
        "energy_std": std,
        "energy_per_site": mean / model.num_spins,
        "energy_imaginary_per_site": imaginary_mean / model.num_spins,
        "energy_std_per_site": std / model.num_spins,
        "energy_stderr_per_site": std / math.sqrt(count) / model.num_spins,
    }
