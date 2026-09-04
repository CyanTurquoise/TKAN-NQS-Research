"""Validate PyTorch forward and Hamiltonian rows against TensorFlow exports."""

import argparse
from pathlib import Path

import numpy as np
import torch

from model import PeriodicRNN
from physics import J1J2Hamiltonian


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--initialization",
        type=Path,
        default=ROOT / "tf_initialization_seed991.npz",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    reference = np.load(args.initialization)
    model = PeriodicRNN(2, units=128, coupling_context=16, seed=991)
    model.load_tensorflow_initialization(args.initialization)
    hamiltonian = J1J2Hamiltonian(2, bond_chunk=4)
    samples = torch.from_numpy(reference["reference_samples"])
    couplings = torch.from_numpy(reference["reference_couplings"])
    log_probabilities, log_amplitudes = model.log_probsamps(samples, couplings)
    local_energies, derivative_local_energies = hamiltonian(
        model,
        samples,
        couplings,
        log_amplitudes,
        use_checkpoint=False,
    )
    np.testing.assert_allclose(
        log_probabilities.detach().numpy(),
        reference["reference_log_probabilities"],
        rtol=2e-5,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        log_amplitudes.detach().numpy(),
        reference["reference_log_amplitudes"],
        rtol=2e-5,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        local_energies.detach().numpy(),
        reference["reference_local_energies"],
        rtol=3e-5,
        atol=3e-5,
    )
    np.testing.assert_allclose(
        derivative_local_energies.detach().numpy(),
        reference["reference_derivative_local_energies"],
        rtol=3e-5,
        atol=3e-5,
    )
    print(
        f"TF_REFERENCE_PASS parameters={model.parameter_count} rows={len(samples)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
