import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import evaluate_conditions
from model import PeriodicRNN
from physics import J1J2Hamiltonian
from train import train_step


def enumerate_binary_states(num_spins):
    indices = np.arange(2**num_spins, dtype=np.int64)
    shifts = np.arange(num_spins - 1, -1, -1, dtype=np.int64)
    states = ((indices[:, None] >> shifts[None, :]) & 1).astype(np.float32)
    return indices, states


def state_index(state):
    powers = 2 ** np.arange(len(state) - 1, -1, -1, dtype=np.int64)
    return int(np.dot(state.astype(np.int64), powers))


def explicit_local_row(state, psi, bonds, weights):
    spins = 2.0 * state - 1.0
    index = state_index(state)
    action = 0.0j
    for (first, second), weight in zip(bonds, weights):
        action += 0.25 * weight * spins[first] * spins[second] * psi[index]
        if spins[first] != spins[second]:
            flipped = state.copy()
            flipped[first] = 1.0 - flipped[first]
            flipped[second] = 1.0 - flipped[second]
            action += 0.5 * weight * psi[state_index(flipped)]
    return action / psi[index]


def test_parameter_count_normalization_sampling_and_rowwise_conditioning():
    full_model = PeriodicRNN(2, units=128, coupling_context=16, seed=991)
    assert full_model.parameter_count == 234805

    model = PeriodicRNN(2, units=4, coupling_context=3, seed=7)
    _, states_array = enumerate_binary_states(4)
    states = torch.from_numpy(states_array)
    for coupling in (0.0, 0.5):
        couplings = torch.full((len(states), 1), coupling)
        log_probabilities, log_amplitudes = model.log_probsamps(states, couplings)
        np.testing.assert_allclose(
            log_probabilities.exp().sum().detach().numpy(), 1.0, atol=1e-6
        )
        assert torch.isfinite(log_amplitudes).all()

    g_unique = torch.tensor([0.0, 0.5])
    samples, couplings, condition_id = model.sample_conditions(g_unique, 4)
    assert samples.shape == (8, 4)
    assert couplings.shape == (8, 1)
    np.testing.assert_array_equal(condition_id.numpy(), [0, 0, 0, 0, 1, 1, 1, 1])

    fixed_samples = states[[3, 12]]
    independent_couplings = torch.tensor([[0.1], [0.4]], requires_grad=True)

    def real_rows(values):
        return model.log_probsamps(fixed_samples, values)[1].real

    def imaginary_rows(values):
        return model.log_probsamps(fixed_samples, values)[1].imag

    real_jacobian = torch.autograd.functional.jacobian(
        real_rows, independent_couplings
    ).detach().numpy()[:, :, 0]
    imaginary_jacobian = torch.autograd.functional.jacobian(
        imaginary_rows, independent_couplings
    ).detach().numpy()[:, :, 0]
    np.testing.assert_allclose(
        real_jacobian - np.diag(np.diag(real_jacobian)), 0.0, atol=1e-7
    )
    np.testing.assert_allclose(
        imaginary_jacobian - np.diag(np.diag(imaginary_jacobian)), 0.0, atol=1e-7
    )


def test_j1j2_and_derivative_local_estimators_match_explicit_l3_rows():
    lattice_size = 3
    model = PeriodicRNN(lattice_size, units=4, coupling_context=3, seed=11)
    hamiltonian = J1J2Hamiltonian(lattice_size, bond_chunk=7)
    _, states_array = enumerate_binary_states(lattice_size * lattice_size)
    states = torch.from_numpy(states_array)
    coupling = 0.37
    all_couplings = torch.full((len(states), 1), coupling)
    _, all_log_amplitudes = model.log_probsamps(states, all_couplings)
    psi = np.exp(all_log_amplitudes.detach().numpy())

    selected_indices = np.asarray([0, 1, 7, 42, 127, 256, 510, 511])
    selected_states = states[selected_indices]
    selected_couplings = torch.full((len(selected_indices), 1), coupling)
    selected_logs = all_log_amplitudes[selected_indices]
    local_energies, derivative_energies = hamiltonian(
        model,
        selected_states,
        selected_couplings,
        selected_logs,
        use_checkpoint=False,
    )

    full_weights = [1.0] * len(hamiltonian.j1_bonds) + [coupling] * len(
        hamiltonian.j2_bonds
    )
    derivative_weights = [0.0] * len(hamiltonian.j1_bonds) + [1.0] * len(
        hamiltonian.j2_bonds
    )
    expected = np.asarray(
        [
            explicit_local_row(
                states_array[index], psi, hamiltonian.bonds, full_weights
            )
            for index in selected_indices
        ]
    )
    expected_derivative = np.asarray(
        [
            explicit_local_row(
                states_array[index], psi, hamiltonian.bonds, derivative_weights
            )
            for index in selected_indices
        ]
    )
    np.testing.assert_allclose(
        local_energies.detach().numpy(), expected, rtol=2e-5, atol=2e-5
    )
    np.testing.assert_allclose(
        derivative_energies.detach().numpy(),
        expected_derivative,
        rtol=2e-5,
        atol=2e-5,
    )


def test_tensorflow_export_matches_pytorch_forward_and_hamiltonian():
    initialization = ROOT / "tf_initialization_seed991.npz"
    reference = np.load(initialization)
    model = PeriodicRNN(2, units=128, coupling_context=16, seed=991)
    model.load_tensorflow_initialization(initialization)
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


def test_coupling_phase_derivative_and_mixed_parameter_gradient():
    model = PeriodicRNN(2, units=4, coupling_context=3, seed=12)
    samples = torch.tensor(
        [[0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]]
    )
    couplings = torch.tensor([[0.2], [0.4]], requires_grad=True)
    phase = model.log_probsamps(samples, couplings)[1].imag
    phase_derivative = torch.autograd.grad(
        phase.sum(), couplings, create_graph=True
    )[0][:, 0]
    mixed_objective = (phase_derivative**2).sum()
    phase_gradient = torch.autograd.grad(
        mixed_objective, model.phase_readout.weight
    )[0]

    epsilon = 1e-3
    plus = model.log_probsamps(samples, couplings.detach() + epsilon)[1].imag
    minus = model.log_probsamps(samples, couplings.detach() - epsilon)[1].imag
    finite_difference = (plus - minus) / (2.0 * epsilon)
    np.testing.assert_allclose(
        phase_derivative.detach().numpy(),
        finite_difference.detach().numpy(),
        rtol=2e-2,
        atol=2e-3,
    )
    assert torch.isfinite(phase_gradient).all()
    assert phase_gradient.norm() > 0.0


def test_one_checkpointed_pinn_step_is_finite_and_updates_coupling_parameters():
    model = PeriodicRNN(2, units=4, coupling_context=3, seed=13)
    hamiltonian = J1J2Hamiltonian(2, bond_chunk=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    before = [
        parameter.detach().clone() for parameter in model.coupling_adapter.parameters()
    ]
    outputs = train_step(
        model,
        hamiltonian,
        optimizer,
        torch.tensor([0.0, 0.5]),
        samples_per_step=4,
        energy_sample_chunk=2,
        variance_weight=0.01,
        gradient_weight=0.001,
    )
    for value in outputs.values():
        assert torch.isfinite(value).all()
    assert any(
        not torch.equal(initial, parameter.detach())
        for initial, parameter in zip(before, model.coupling_adapter.parameters())
    )


def test_streaming_evaluation_reports_real_stderr_and_complex_variance():
    model = PeriodicRNN(2, units=4, coupling_context=3, seed=15)
    hamiltonian = J1J2Hamiltonian(2, bond_chunk=4)
    rows = evaluate_conditions(
        model, hamiltonian, [0.0, 0.5], num_samples=4, sample_chunk=2
    )
    assert len(rows) == 2
    for row in rows:
        assert all(np.isfinite(value) for value in row.values())
        assert (
            row["energy_standard_deviation"]
            <= row["complex_standard_deviation"] + 1e-6
        )
