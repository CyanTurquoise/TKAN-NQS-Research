"""Validate the deterministic PyTorch PINN loss/gradient against TensorFlow."""

from pathlib import Path

import numpy as np
import torch

from model import PeriodicRNN
from physics import J1J2Hamiltonian
from train import complex_abs_square, residual_surrogate


ROOT = Path(__file__).resolve().parent


def main():
    reference = np.load(ROOT / "tf_fixed_gradient_reference_seed991.npz")
    model = PeriodicRNN(2, units=128, coupling_context=16, seed=991)
    model.load_tensorflow_initialization(ROOT / "tf_initialization_seed991.npz")
    hamiltonian = J1J2Hamiltonian(2, bond_chunk=4)
    samples = torch.from_numpy(reference["samples"])
    couplings = torch.from_numpy(reference["couplings"]).requires_grad_(True)
    condition_id = torch.tensor([0, 0, 1, 1])

    logp, logpsi = model.log_probsamps(samples, couplings)
    local_energy, derivative_operator = hamiltonian(
        model, samples, couplings, logpsi, use_checkpoint=False
    )
    dlog = torch.complex(
        torch.autograd.grad(
            logpsi.real.sum(), couplings, create_graph=True, retain_graph=True
        )[0][:, 0],
        torch.autograd.grad(
            logpsi.imag.sum(), couplings, create_graph=True, retain_graph=True
        )[0][:, 0],
    )
    dlocal = torch.complex(
        torch.autograd.grad(
            local_energy.real.sum(), couplings, create_graph=True, retain_graph=True
        )[0][:, 0],
        torch.autograd.grad(
            local_energy.imag.sum(), couplings, create_graph=True, retain_graph=True
        )[0][:, 0],
    )
    mean_energy = local_energy.reshape(2, 2).mean(dim=1)
    centered = local_energy - mean_energy[condition_id]
    energy_surrogate = 2.0 * (
        logpsi.conj() * centered.detach()
    ).reshape(2, 2).mean(dim=1).mean().real
    mean_operator = derivative_operator.reshape(2, 2).mean(dim=1)
    covariance = (dlog.conj() * centered).reshape(2, 2).mean(dim=1)
    total_derivative = mean_operator.real + 2.0 * covariance.real
    gradient_residual = dlocal - torch.complex(
        total_derivative[condition_id], torch.zeros(4)
    )
    variance_surrogate, variance = residual_surrogate(
        complex_abs_square(centered), logp, 2
    )
    gradient_surrogate, gradient_loss = residual_surrogate(
        complex_abs_square(gradient_residual), logp, 2
    )
    loss = energy_surrogate + 0.01 * variance_surrogate + 0.001 * gradient_surrogate
    loss.backward()

    np.testing.assert_allclose(loss.detach().numpy(), reference["loss"], rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(
        mean_energy.detach().numpy(), reference["mean_energy"], rtol=3e-5, atol=3e-5
    )
    np.testing.assert_allclose(
        variance.detach().numpy(), reference["variance"], rtol=3e-5, atol=3e-5
    )
    np.testing.assert_allclose(
        gradient_loss.detach().numpy(), reference["gradient_loss"], rtol=3e-5, atol=3e-5
    )
    np.testing.assert_allclose(
        total_derivative.detach().numpy(),
        reference["total_derivative"],
        rtol=3e-5,
        atol=3e-5,
    )

    gradients = {
        "rnn_W": model.rnn.W.grad,
        "rnn_b": model.rnn.b.grad,
        "rnn_Wg": model.rnn.Wg.grad,
        "rnn_bg": model.rnn.bg.grad,
        "rnn_Wmerge": model.rnn.Wmerge.grad,
        "readout_kernel": model.readout.weight.grad.T,
        "readout_bias": model.readout.bias.grad,
        "phase_readout_kernel": model.phase_readout.weight.grad.T,
        "phase_readout_bias": model.phase_readout.bias.grad,
        "coupling_residual_scale": model.coupling_adapter.residual_scale.grad,
        "coupling_encoder_1_kernel": model.coupling_adapter.encoder_1.weight.grad.T,
        "coupling_encoder_1_bias": model.coupling_adapter.encoder_1.bias.grad,
        "coupling_encoder_2_kernel": model.coupling_adapter.encoder_2.weight.grad.T,
        "coupling_encoder_2_bias": model.coupling_adapter.encoder_2.bias.grad,
        "coupling_residual_1_kernel": model.coupling_adapter.residual_1.weight.grad.T,
        "coupling_residual_1_bias": model.coupling_adapter.residual_1.bias.grad,
        "coupling_residual_2_kernel": model.coupling_adapter.residual_2.weight.grad.T,
        "coupling_residual_2_bias": model.coupling_adapter.residual_2.bias.grad,
    }
    for name, gradient in gradients.items():
        np.testing.assert_allclose(
            gradient.detach().numpy(),
            reference[f"gradient_{name}"],
            rtol=2e-3,
            atol=2e-4,
        )
    print(f"TF_FIXED_GRADIENT_PASS tensors={len(gradients)}", flush=True)


if __name__ == "__main__":
    main()
