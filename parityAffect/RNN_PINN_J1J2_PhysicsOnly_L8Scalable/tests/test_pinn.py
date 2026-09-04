import importlib.util
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import PeriodicRNN
from physics import J1J2Hamiltonian
from train import (
    chunked_estimator,
    complex_abs_square,
    make_train_step,
    residual_surrogate,
    segment_mean,
)
from evaluate import evaluate_conditions


STATIC_PHYSICS_PATH = ROOT.parent / "RNN_PINN_J1J2_PhysicsOnly" / "physics.py"
STATIC_PHYSICS_SPEC = importlib.util.spec_from_file_location(
    "static_pinn_physics",
    STATIC_PHYSICS_PATH,
)
STATIC_PHYSICS = importlib.util.module_from_spec(STATIC_PHYSICS_SPEC)
STATIC_PHYSICS_SPEC.loader.exec_module(STATIC_PHYSICS)
StaticJ1J2Hamiltonian = STATIC_PHYSICS.J1J2Hamiltonian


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


def enumerated_energy(model, hamiltonian, states, coupling):
    couplings = tf.fill((len(states), 1), tf.constant(coupling, tf.float32))
    log_probabilities, log_amplitudes = model.log_probsamps(states, couplings)
    local_energies = hamiltonian(model, states, couplings, log_amplitudes)
    probabilities = tf.exp(log_probabilities)
    return tf.reduce_sum(probabilities * tf.math.real(local_energies))


def static_chunked_estimator(
    estimator,
    model,
    samples,
    couplings,
    log_amplitudes,
    sample_chunk,
):
    chunks = []
    for start in range(0, len(samples), sample_chunk):
        stop = min(start + sample_chunk, len(samples))
        chunks.append(
            estimator(
                model,
                samples[start:stop],
                couplings[start:stop],
                log_amplitudes[start:stop],
            )
        )
    return tf.concat(chunks, axis=0)


def fixed_sample_objective(model, hamiltonian, samples, couplings, condition_id, use_while):
    estimator = chunked_estimator if use_while else static_chunked_estimator
    variables = model.trainable_variables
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
            local_energies = estimator(
                hamiltonian,
                model,
                samples,
                couplings,
                log_amplitudes,
                3,
            )
            summed_log_real = tf.reduce_sum(tf.math.real(log_amplitudes))
            summed_log_imaginary = tf.reduce_sum(tf.math.imag(log_amplitudes))
            summed_energy_real = tf.reduce_sum(tf.math.real(local_energies))
            summed_energy_imaginary = tf.reduce_sum(tf.math.imag(local_energies))

        coupling_log_derivative = tf.complex(
            coupling_tape.gradient(summed_log_real, couplings)[:, 0],
            coupling_tape.gradient(summed_log_imaginary, couplings)[:, 0],
        )
        fixed_sample_energy_derivative = tf.complex(
            coupling_tape.gradient(summed_energy_real, couplings)[:, 0],
            coupling_tape.gradient(summed_energy_imaginary, couplings)[:, 0],
        )
        mean_energy = segment_mean(local_energies, condition_id, 2)
        centered_energies = local_energies - tf.gather(mean_energy, condition_id)
        energy_surrogate = 2.0 * tf.math.real(
            tf.reduce_mean(
                segment_mean(
                    tf.math.conj(log_amplitudes)
                    * tf.stop_gradient(centered_energies),
                    condition_id,
                    2,
                )
            )
        )
        derivative_local_energies = estimator(
            hamiltonian.derivative,
            model,
            samples,
            couplings,
            log_amplitudes,
            3,
        )
        mean_derivative_operator = segment_mean(
            derivative_local_energies,
            condition_id,
            2,
        )
        coupling_covariance = segment_mean(
            tf.math.conj(coupling_log_derivative) * centered_energies,
            condition_id,
            2,
        )
        total_energy_derivative = tf.math.real(mean_derivative_operator) + (
            2.0 * tf.math.real(coupling_covariance)
        )
        gradient_residual = fixed_sample_energy_derivative - tf.complex(
            tf.gather(total_energy_derivative, condition_id),
            tf.zeros_like(condition_id, tf.float32),
        )
        variance_surrogate, variance = residual_surrogate(
            complex_abs_square(centered_energies),
            log_probabilities,
            condition_id,
            2,
        )
        gradient_surrogate, gradient_residual_norm = residual_surrogate(
            complex_abs_square(gradient_residual),
            log_probabilities,
            condition_id,
            2,
        )
        loss = energy_surrogate + 0.01 * variance_surrogate + (
            0.001 * gradient_surrogate
        )
    gradients = parameter_tape.gradient(loss, variables)
    outputs = (
        local_energies,
        derivative_local_energies,
        coupling_log_derivative,
        fixed_sample_energy_derivative,
        mean_energy,
        variance,
        gradient_residual_norm,
        total_energy_derivative,
        loss,
    )
    return outputs, gradients


def fixed_bond_objective(model, hamiltonian, samples, coupling_values):
    couplings = tf.Variable(coupling_values, tf.float32)
    variables = model.trainable_variables
    with tf.GradientTape() as parameter_tape:
        with tf.GradientTape(
            persistent=True,
            watch_accessed_variables=False,
        ) as coupling_tape:
            coupling_tape.watch(couplings)
            _, log_amplitudes = model.log_probsamps(samples, couplings)
            local_energies = hamiltonian(
                model,
                samples,
                couplings,
                log_amplitudes,
            )
            summed_energy_real = tf.reduce_sum(tf.math.real(local_energies))
            summed_energy_imaginary = tf.reduce_sum(tf.math.imag(local_energies))
        fixed_sample_derivative = tf.complex(
            coupling_tape.gradient(summed_energy_real, couplings)[:, 0],
            coupling_tape.gradient(summed_energy_imaginary, couplings)[:, 0],
        )
        derivative_energies = hamiltonian.derivative(
            model,
            samples,
            couplings,
            log_amplitudes,
        )
        objective = tf.reduce_sum(complex_abs_square(local_energies)) + (
            0.1 * tf.reduce_sum(complex_abs_square(fixed_sample_derivative))
        ) + 0.01 * tf.reduce_sum(complex_abs_square(derivative_energies))
    gradients = parameter_tape.gradient(objective, variables)
    return (
        local_energies,
        derivative_energies,
        fixed_sample_derivative,
        objective,
    ), gradients


def test_conditioned_wavefunction_normalization_sampling_and_batch_independence():
    model = PeriodicRNN(2, units=4, coupling_context=3, seed=7)
    _, states = enumerate_binary_states(4)

    for coupling in (0.0, 0.5):
        couplings = tf.fill((len(states), 1), tf.constant(coupling, tf.float32))
        log_probabilities, log_amplitudes = model.log_probsamps(states, couplings)
        np.testing.assert_allclose(
            np.sum(np.exp(log_probabilities.numpy())),
            1.0,
            atol=1e-6,
        )
        assert np.all(np.isfinite(log_amplitudes.numpy()))

    samples, couplings, condition_id = model.sample_conditions([0.0, 0.5], 4)
    assert samples.shape == (8, 4)
    assert couplings.shape == (8, 1)
    np.testing.assert_array_equal(condition_id.numpy(), [0, 0, 0, 0, 1, 1, 1, 1])

    fixed_samples = tf.constant(states[[3, 12]], tf.float32)
    independent_couplings = tf.Variable([[0.1], [0.4]], tf.float32)
    with tf.GradientTape(persistent=True) as tape:
        _, independent_log_amplitudes = model.log_probsamps(
            fixed_samples,
            independent_couplings,
        )
        real_values = tf.math.real(independent_log_amplitudes)
        imaginary_values = tf.math.imag(independent_log_amplitudes)
    real_jacobian = tape.jacobian(real_values, independent_couplings).numpy()[:, :, 0]
    imaginary_jacobian = tape.jacobian(
        imaginary_values,
        independent_couplings,
    ).numpy()[:, :, 0]
    np.testing.assert_allclose(real_jacobian - np.diag(np.diag(real_jacobian)), 0.0)
    np.testing.assert_allclose(
        imaginary_jacobian - np.diag(np.diag(imaginary_jacobian)),
        0.0,
    )


def test_j1j2_and_derivative_local_estimators_match_explicit_l3_rows():
    lattice_size = 3
    model = PeriodicRNN(lattice_size, units=4, coupling_context=3, seed=11)
    hamiltonian = J1J2Hamiltonian(lattice_size, bond_chunk=7)
    _, states = enumerate_binary_states(lattice_size * lattice_size)
    coupling = 0.37
    all_couplings = tf.fill((len(states), 1), tf.constant(coupling, tf.float32))
    _, all_log_amplitudes = model.log_probsamps(states, all_couplings)
    psi = np.exp(all_log_amplitudes.numpy())

    selected_indices = np.asarray([0, 1, 7, 42, 127, 256, 510, 511])
    selected_states = tf.constant(states[selected_indices], tf.float32)
    selected_couplings = tf.fill(
        (len(selected_indices), 1),
        tf.constant(coupling, tf.float32),
    )
    selected_logs = tf.gather(all_log_amplitudes, selected_indices)
    local_energies = hamiltonian(
        model,
        selected_states,
        selected_couplings,
        selected_logs,
    ).numpy()
    derivative_energies = hamiltonian.derivative(
        model,
        selected_states,
        selected_couplings,
        selected_logs,
    ).numpy()

    full_weights = [1.0] * len(hamiltonian.j1_bonds) + [coupling] * len(
        hamiltonian.j2_bonds
    )
    derivative_weights = [0.0] * len(hamiltonian.j1_bonds) + [1.0] * len(
        hamiltonian.j2_bonds
    )
    expected = np.asarray(
        [
            explicit_local_row(states[index], psi, hamiltonian.bonds, full_weights)
            for index in selected_indices
        ]
    )
    expected_derivative = np.asarray(
        [
            explicit_local_row(
                states[index],
                psi,
                hamiltonian.bonds,
                derivative_weights,
            )
            for index in selected_indices
        ]
    )
    np.testing.assert_allclose(local_energies, expected, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(
        derivative_energies,
        expected_derivative,
        rtol=2e-5,
        atol=2e-5,
    )


def test_bond_while_loop_matches_static_nested_derivatives_and_gradients():
    model = PeriodicRNN(2, units=4, coupling_context=3, seed=23)
    static_hamiltonian = StaticJ1J2Hamiltonian(2, bond_chunk=3)
    while_hamiltonian = J1J2Hamiltonian(2, bond_chunk=3)
    samples = tf.constant(
        [
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
        ],
        tf.float32,
    )
    coupling_values = [[0.0], [0.1], [0.2], [0.4], [0.5]]
    reference_outputs, reference_gradients = fixed_bond_objective(
        model,
        static_hamiltonian,
        samples,
        coupling_values,
    )
    while_outputs, while_gradients = fixed_bond_objective(
        model,
        while_hamiltonian,
        samples,
        coupling_values,
    )

    for reference, candidate in zip(reference_outputs, while_outputs):
        np.testing.assert_allclose(
            candidate.numpy(),
            reference.numpy(),
            rtol=2e-5,
            atol=5e-6,
        )
    assert [gradient is None for gradient in reference_gradients] == [
        gradient is None for gradient in while_gradients
    ]
    reference_flat = []
    while_flat = []
    for reference, candidate in zip(reference_gradients, while_gradients):
        if reference is None:
            continue
        np.testing.assert_allclose(
            candidate.numpy(),
            reference.numpy(),
            rtol=4e-4,
            atol=2e-5,
        )
        reference_flat.append(tf.reshape(reference, (-1,)))
        while_flat.append(tf.reshape(candidate, (-1,)))
    reference_flat = tf.concat(reference_flat, axis=0)
    while_flat = tf.concat(while_flat, axis=0)
    cosine = tf.tensordot(reference_flat, while_flat, 1) / (
        tf.norm(reference_flat) * tf.norm(while_flat)
    )
    assert np.isfinite(tf.linalg.global_norm(while_gradients).numpy())
    assert tf.linalg.global_norm(while_gradients).numpy() > 0.0
    assert cosine.numpy() > 0.9999


def test_coupling_phase_derivative_matches_finite_difference_and_has_mixed_gradient():
    model = PeriodicRNN(2, units=4, coupling_context=3, seed=12)
    samples = tf.constant(
        [[0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]],
        tf.float32,
    )
    couplings = tf.Variable([[0.2], [0.4]], tf.float32)
    with tf.GradientTape() as parameter_tape:
        with tf.GradientTape(watch_accessed_variables=False) as coupling_tape:
            coupling_tape.watch(couplings)
            _, log_amplitudes = model.log_probsamps(samples, couplings)
            summed_phase = tf.reduce_sum(tf.math.imag(log_amplitudes))
        phase_derivative = coupling_tape.gradient(summed_phase, couplings)[:, 0]
        mixed_objective = tf.reduce_sum(phase_derivative**2)
    phase_gradients = parameter_tape.gradient(
        mixed_objective,
        model.phase_readout.trainable_variables,
    )

    epsilon = 1e-3
    plus = model.log_probsamps(samples, couplings + epsilon)[1]
    minus = model.log_probsamps(samples, couplings - epsilon)[1]
    finite_difference = (
        tf.math.imag(plus) - tf.math.imag(minus)
    ) / (2.0 * epsilon)
    np.testing.assert_allclose(
        phase_derivative.numpy(),
        finite_difference.numpy(),
        rtol=2e-2,
        atol=2e-3,
    )
    connected_phase_gradients = [
        gradient for gradient in phase_gradients if gradient is not None
    ]
    assert connected_phase_gradients
    assert np.isfinite(tf.linalg.global_norm(connected_phase_gradients).numpy())
    assert tf.linalg.global_norm(connected_phase_gradients).numpy() > 0.0

    phase_kernel = model.phase_readout.trainable_variables[0]
    phase_kernel_gradient = phase_gradients[0]
    direction = phase_kernel_gradient / tf.norm(phase_kernel_gradient)
    original_kernel = phase_kernel.numpy().copy()

    def mixed_phase_objective():
        fixed_couplings = tf.constant([[0.2], [0.4]], tf.float32)
        with tf.GradientTape(watch_accessed_variables=False) as inner_tape:
            inner_tape.watch(fixed_couplings)
            phase_values = tf.math.imag(
                model.log_probsamps(samples, fixed_couplings)[1]
            )
            phase_sum = tf.reduce_sum(phase_values)
        derivative = inner_tape.gradient(phase_sum, fixed_couplings)
        return tf.reduce_sum(derivative**2)

    direction_epsilon = 1e-2
    phase_kernel.assign(original_kernel + direction_epsilon * direction)
    objective_plus = mixed_phase_objective()
    phase_kernel.assign(original_kernel - direction_epsilon * direction)
    objective_minus = mixed_phase_objective()
    phase_kernel.assign(original_kernel)
    finite_difference_direction = (
        objective_plus - objective_minus
    ) / (2.0 * direction_epsilon)
    automatic_direction = tf.reduce_sum(phase_kernel_gradient * direction)
    np.testing.assert_allclose(
        automatic_direction.numpy(),
        finite_difference_direction.numpy(),
        rtol=2e-2,
        atol=1e-7,
    )


def test_total_energy_coupling_derivative_matches_exact_enumeration():
    model = PeriodicRNN(2, units=4, coupling_context=3, seed=14)
    hamiltonian = J1J2Hamiltonian(2, bond_chunk=4)
    _, states_array = enumerate_binary_states(4)
    states = tf.constant(states_array, tf.float32)
    coupling = 0.3
    coupling_rows = tf.Variable(
        tf.fill((len(states_array), 1), tf.constant(coupling, tf.float32))
    )

    with tf.GradientTape(
        persistent=True,
        watch_accessed_variables=False,
    ) as coupling_tape:
        coupling_tape.watch(coupling_rows)
        log_probabilities, log_amplitudes = model.log_probsamps(
            states,
            coupling_rows,
        )
        local_energies = hamiltonian(
            model,
            states,
            coupling_rows,
            log_amplitudes,
        )
        summed_log_real = tf.reduce_sum(tf.math.real(log_amplitudes))
        summed_log_imaginary = tf.reduce_sum(tf.math.imag(log_amplitudes))
    coupling_log_derivative = tf.complex(
        coupling_tape.gradient(summed_log_real, coupling_rows)[:, 0],
        coupling_tape.gradient(summed_log_imaginary, coupling_rows)[:, 0],
    )

    probabilities = tf.exp(log_probabilities)
    mean_energy = tf.reduce_sum(
        tf.cast(probabilities, tf.complex64) * local_energies
    )
    derivative_local_energies = hamiltonian.derivative(
        model,
        states,
        coupling_rows,
        log_amplitudes,
    )
    analytic_derivative = tf.math.real(
        tf.reduce_sum(
            tf.cast(probabilities, tf.complex64) * derivative_local_energies
        )
    ) + 2.0 * tf.math.real(
        tf.reduce_sum(
            tf.cast(probabilities, tf.complex64)
            * tf.math.conj(coupling_log_derivative)
            * (local_energies - mean_energy)
        )
    )

    epsilon = 1e-2
    finite_difference = (
        enumerated_energy(model, hamiltonian, states, coupling + epsilon)
        - enumerated_energy(model, hamiltonian, states, coupling - epsilon)
    ) / (2.0 * epsilon)
    np.testing.assert_allclose(
        analytic_derivative.numpy(),
        finite_difference.numpy(),
        rtol=2e-2,
        atol=2e-2,
    )


def test_condition_evaluation_separates_real_stderr_from_complex_variance():
    model = PeriodicRNN(2, units=4, coupling_context=3, seed=15)
    hamiltonian = J1J2Hamiltonian(2, bond_chunk=4)
    rows = evaluate_conditions(
        model,
        hamiltonian,
        [0.0, 0.5],
        num_samples=4,
        sample_chunk=2,
    )
    assert len(rows) == 2
    for row in rows:
        assert all(np.isfinite(value) for value in row.values())
        assert (
            row["energy_standard_deviation"]
            <= row["complex_standard_deviation"] + 1e-6
        )


def test_chunked_estimator_preserves_order_tail_and_constant_graph_size():
    class RowEstimator:
        def __call__(self, model, samples, couplings, log_amplitudes):
            del model, log_amplitudes
            return tf.complex(samples[:, 0], couplings[:, 0])

    samples = tf.reshape(tf.range(5, dtype=tf.float32), (5, 1))
    couplings = samples + 10.0
    log_amplitudes = tf.complex(tf.zeros(5), tf.zeros(5))
    expected = tf.complex(samples[:, 0], couplings[:, 0]).numpy()
    estimator = RowEstimator()
    graph_sizes = []
    for sample_chunk in (2, 3, 8):
        @tf.function
        def evaluate():
            return chunked_estimator(
                estimator,
                None,
                samples,
                couplings,
                log_amplitudes,
                sample_chunk,
            )

        result = evaluate()
        np.testing.assert_array_equal(result.numpy(), expected)
        graph_sizes.append(len(evaluate.get_concrete_function().graph.as_graph_def().node))
    assert len(set(graph_sizes)) == 1


def test_while_chunking_matches_static_nested_tape_outputs_and_gradients():
    model = PeriodicRNN(2, units=4, coupling_context=3, seed=19)
    hamiltonian = J1J2Hamiltonian(2, bond_chunk=3)
    samples = tf.constant(
        [
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
        ],
        tf.float32,
    )
    condition_id = tf.constant([0, 0, 1, 1, 1], tf.int32)
    couplings = tf.Variable([[0.0], [0.0], [0.5], [0.5], [0.5]], tf.float32)

    reference_outputs, reference_gradients = fixed_sample_objective(
        model,
        hamiltonian,
        samples,
        couplings,
        condition_id,
        use_while=False,
    )
    while_outputs, while_gradients = fixed_sample_objective(
        model,
        hamiltonian,
        samples,
        couplings,
        condition_id,
        use_while=True,
    )

    for reference, candidate in zip(reference_outputs, while_outputs):
        np.testing.assert_allclose(
            candidate.numpy(),
            reference.numpy(),
            rtol=2e-5,
            atol=5e-6,
        )

    assert [gradient is None for gradient in reference_gradients] == [
        gradient is None for gradient in while_gradients
    ]
    reference_flat = []
    while_flat = []
    for reference, candidate in zip(reference_gradients, while_gradients):
        if reference is None:
            continue
        np.testing.assert_allclose(
            candidate.numpy(),
            reference.numpy(),
            rtol=3e-4,
            atol=1e-5,
        )
        reference_flat.append(tf.reshape(reference, (-1,)))
        while_flat.append(tf.reshape(candidate, (-1,)))
    reference_flat = tf.concat(reference_flat, axis=0)
    while_flat = tf.concat(while_flat, axis=0)
    cosine = tf.tensordot(reference_flat, while_flat, 1) / (
        tf.norm(reference_flat) * tf.norm(while_flat)
    )
    assert np.isfinite(tf.linalg.global_norm(while_gradients).numpy())
    assert tf.linalg.global_norm(while_gradients).numpy() > 0.0
    assert cosine.numpy() > 0.9999

    variables = model.trainable_variables
    phase_indices = [
        index
        for index, variable in enumerate(variables)
        if any(variable is phase for phase in model.phase_readout.trainable_variables)
    ]
    coupling_indices = [
        index
        for index, variable in enumerate(variables)
        if any(
            variable is coupling
            for coupling in model.coupling_adapter.trainable_variables
        )
    ]
    assert tf.linalg.global_norm(
        [while_gradients[index] for index in phase_indices]
    ).numpy() > 0.0
    assert tf.linalg.global_norm(
        [while_gradients[index] for index in coupling_indices]
    ).numpy() > 0.0


def test_one_pinn_training_step_is_finite_and_updates_coupling_parameters():
    model = PeriodicRNN(2, units=4, coupling_context=3, seed=13)
    hamiltonian = J1J2Hamiltonian(2, bond_chunk=4)
    optimizer = tf.keras.optimizers.Adam(5e-5)
    before = [
        variable.numpy().copy()
        for variable in model.coupling_adapter.trainable_variables
    ]
    train_step = make_train_step(
        model,
        hamiltonian,
        optimizer,
        [0.0, 0.5],
        samples_per_step=4,
        energy_sample_chunk=2,
        variance_weight=0.01,
        gradient_weight=0.001,
    )
    for _ in range(2):
        outputs = train_step()
        for output in outputs:
            assert np.all(np.isfinite(output.numpy()))
    assert any(
        np.any(initial != variable.numpy())
        for initial, variable in zip(
            before,
            model.coupling_adapter.trainable_variables,
        )
    )
