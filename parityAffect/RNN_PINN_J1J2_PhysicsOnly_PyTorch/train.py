"""VMC energy plus variance and coupling-gradient physics residuals."""

import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


def complex_abs_square(values):
    return (values.conj() * values).real


def residual_surrogate(element_loss, log_probabilities, num_conditions):
    grouped_loss = element_loss.reshape(num_conditions, -1).mean(dim=1)
    grouped_log_probability = log_probabilities.reshape(num_conditions, -1).sum(dim=1)
    path_loss = grouped_loss.mean()
    score_loss = (grouped_loss.detach() * grouped_log_probability).mean()
    return path_loss + score_loss, grouped_loss


def train_step(
    model,
    hamiltonian,
    optimizer,
    g_unique,
    samples_per_step=100,
    energy_sample_chunk=2,
    variance_weight=0.01,
    gradient_weight=0.001,
):
    num_conditions = len(g_unique)
    samples_per_condition = samples_per_step // num_conditions
    samples, couplings, condition_id = model.sample_conditions(
        g_unique, samples_per_condition
    )
    couplings = couplings.detach().requires_grad_(True)
    optimizer.zero_grad()

    log_probabilities, log_amplitudes = checkpoint(
        model.log_probsamps,
        samples,
        couplings,
        use_reentrant=False,
    )
    local_energy_chunks = []
    derivative_operator_chunks = []
    for start in range(0, samples_per_step, energy_sample_chunk):
        stop = min(start + energy_sample_chunk, samples_per_step)
        local_energies, derivative_local_energies = hamiltonian(
            model,
            samples[start:stop],
            couplings[start:stop],
            log_amplitudes[start:stop],
            use_checkpoint=True,
        )
        local_energy_chunks.append(local_energies)
        derivative_operator_chunks.append(derivative_local_energies)
    local_energies = torch.cat(local_energy_chunks)
    derivative_local_energies = torch.cat(derivative_operator_chunks)

    dlog_real = torch.autograd.grad(
        log_amplitudes.real.sum(),
        couplings,
        create_graph=True,
        retain_graph=True,
    )[0][:, 0]
    dlog_imaginary = torch.autograd.grad(
        log_amplitudes.imag.sum(),
        couplings,
        create_graph=True,
        retain_graph=True,
    )[0][:, 0]
    denergy_real = torch.autograd.grad(
        local_energies.real.sum(),
        couplings,
        create_graph=True,
        retain_graph=True,
    )[0][:, 0]
    denergy_imaginary = torch.autograd.grad(
        local_energies.imag.sum(),
        couplings,
        create_graph=True,
        retain_graph=True,
    )[0][:, 0]
    coupling_log_derivative = torch.complex(dlog_real, dlog_imaginary)
    fixed_sample_energy_derivative = torch.complex(
        denergy_real, denergy_imaginary
    )

    mean_energy = local_energies.reshape(num_conditions, -1).mean(dim=1)
    centered_energies = local_energies - mean_energy[condition_id]
    grouped_energy_surrogate = (
        log_amplitudes.conj() * centered_energies.detach()
    ).reshape(num_conditions, -1).mean(dim=1)
    energy_surrogate = 2.0 * grouped_energy_surrogate.mean().real

    mean_derivative_operator = derivative_local_energies.reshape(
        num_conditions, -1
    ).mean(dim=1)
    coupling_covariance = (
        coupling_log_derivative.conj() * centered_energies
    ).reshape(num_conditions, -1).mean(dim=1)
    total_energy_derivative = (
        mean_derivative_operator.real + 2.0 * coupling_covariance.real
    )

    gradient_residual = fixed_sample_energy_derivative - torch.complex(
        total_energy_derivative[condition_id],
        torch.zeros_like(total_energy_derivative[condition_id]),
    )
    variance_elements = complex_abs_square(centered_energies)
    gradient_elements = complex_abs_square(gradient_residual)
    variance_surrogate, variance_by_condition = residual_surrogate(
        variance_elements, log_probabilities, num_conditions
    )
    gradient_surrogate, gradient_by_condition = residual_surrogate(
        gradient_elements, log_probabilities, num_conditions
    )
    loss_surrogate = (
        energy_surrogate
        + variance_weight * variance_surrogate
        + gradient_weight * gradient_surrogate
    )
    loss_surrogate.backward()
    gradient_norm = torch.linalg.vector_norm(
        torch.stack([parameter.grad.norm(2) for parameter in model.parameters()])
    )
    torch.nn.utils.clip_grad_value_(model.parameters(), 10.0)
    optimizer.step()

    return {
        "loss_surrogate": loss_surrogate.detach(),
        "mean_energy": mean_energy.detach(),
        "imaginary_energy": mean_energy.imag.detach(),
        "variance": variance_by_condition.detach(),
        "gradient_residual": gradient_by_condition.detach(),
        "energy_derivative": total_energy_derivative.detach(),
        "gradient_norm": gradient_norm.detach(),
        "mean_log_probability": log_probabilities.mean().detach(),
    }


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
    g_values = [float(value) for value in np.reshape(g_unique.cpu().numpy(), (-1,))]
    rows = []
    for step in range(1, steps + 1):
        started = time.time()
        outputs = train_step(
            model,
            hamiltonian,
            optimizer,
            g_unique,
            samples_per_step=samples_per_step,
            energy_sample_chunk=energy_sample_chunk,
            variance_weight=variance_weight,
            gradient_weight=gradient_weight,
        )
        row = {
            "step": step,
            "loss_surrogate": float(outputs["loss_surrogate"].cpu()),
            "mean_energy_per_site": float(outputs["mean_energy"].real.mean().cpu())
            / model.num_spins,
            "mean_variance_per_site": float(outputs["variance"].mean().cpu())
            / model.num_spins,
            "mean_gradient_residual_per_site": float(
                outputs["gradient_residual"].mean().cpu()
            )
            / model.num_spins,
            "gradient_norm": float(outputs["gradient_norm"].cpu()),
            "mean_log_probability": float(outputs["mean_log_probability"].cpu()),
            "step_seconds": time.time() - started,
        }
        for index, coupling in enumerate(g_values):
            label = str(coupling).replace(".", "p")
            row[f"energy_g{label}_per_site"] = float(
                outputs["mean_energy"][index].real.cpu()
            ) / model.num_spins
            row[f"imaginary_energy_g{label}_per_site"] = float(
                outputs["mean_energy"][index].imag.cpu()
            ) / model.num_spins
            row[f"variance_g{label}_per_site"] = float(
                outputs["variance"][index].cpu()
            ) / model.num_spins
            row[f"gradient_residual_g{label}_per_site"] = float(
                outputs["gradient_residual"][index].cpu()
            ) / model.num_spins
            row[f"denergy_dg_g{label}"] = float(
                outputs["energy_derivative"][index].cpu()
            )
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
