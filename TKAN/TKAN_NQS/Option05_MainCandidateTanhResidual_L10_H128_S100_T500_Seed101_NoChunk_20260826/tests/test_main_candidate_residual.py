"""Focused contracts for the zero-delta signed main-candidate residual."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from main_candidate_residual_model import (
    ETA_INITIAL_VALUE,
    HalfForgetBiasInitNQS,
    MainCandidateTanhResidualNQS,
    build_model,
)
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    EXPECTED_SOURCE_HASHES,
    FORGET_BIAS_INITIAL_VALUE,
    LATTICE_SIZE,
    LEARNING_RATE,
    PARENT_PARAMETER_COUNT,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources


PROJECT = Path(__file__).resolve().parents[1]
ETA_SUFFIX = "/main_candidate_tanh_residual_scale"


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def variable_map(model, omit_eta=False):
    variables = {}
    for variable in model.trainable_variables:
        if omit_eta and variable.path.endswith(ETA_SUFFIX):
            continue
        variables[variable.path] = variable
    return variables


def cell_inputs(units=8):
    inputs = tf.constant([[1.0, 0.0]], tf.float32)
    states = [
        tf.reshape(tf.linspace(-0.4, 0.3, units), (1, units)),
        tf.reshape(tf.linspace(0.2, 0.9, units), (1, units)),
        *[
            tf.reshape(tf.linspace(-0.2, 0.5, 8), (1, 8))
            for _ in range(5)
        ],
    ]
    vertical_spin = tf.constant([[0.0, 1.0]], tf.float32)
    boundary_spin = tf.constant([[1.0, 0.0]], tf.float32)
    boundary_hidden = tf.reshape(
        tf.linspace(0.1, 0.8, units), (1, units)
    )
    return inputs, states, vertical_spin, boundary_spin, boundary_hidden


def candidate_terms(
    cell,
    inputs,
    states,
    vertical_spin,
    boundary_spin,
    boundary_hidden,
):
    gates = (
        tf.matmul(inputs, cell.kernel)
        + tf.matmul(states[0], cell.recurrent_kernel)
        + cell.bias
    )
    input_logit, _, candidate_logit = tf.split(gates, 3, axis=1)
    input_gate = tf.sigmoid(input_logit)
    branch_outputs = []
    for index, (branch, branch_state) in enumerate(
        zip(cell.branches, states[2:])
    ):
        branch_input = tf.matmul(
            inputs, cell.sub_tkan_recurrent_kernel_inputs[index]
        )
        branch_input += tf.matmul(
            branch_state, cell.sub_tkan_recurrent_kernel_states[index]
        )
        branch_input += tf.matmul(
            states[0], cell.branch_hidden_context_kernel[index]
        )
        branch_input += tf.matmul(
            vertical_spin, cell.branch_vertical_spin_kernel[index]
        )
        branch_input += tf.matmul(
            boundary_spin, cell.branch_boundary_spin_kernel[index]
        )
        branch_input += cell.branch_vertical_wrap_hidden_scale[
            index
        ] * tf.matmul(
            boundary_hidden, cell.branch_hidden_context_kernel[index]
        )
        branch_outputs.append(branch(branch_input, training=False))
    flattened = tf.reshape(
        tf.transpose(tf.stack(branch_outputs, axis=0), perm=(1, 0, 2)),
        (
            tf.shape(inputs)[0],
            len(cell.branches) * cell.sub_kan_output_dim,
        ),
    )
    kan_logit = (
        tf.matmul(flattened, cell.aggregated_weight) + cell.aggregated_bias
    )
    effective_candidate_logit = (
        candidate_logit + cell.candidate_kan_scale * kan_logit
    )
    return input_gate, candidate_logit, kan_logit, effective_candidate_logit


def conditional_before_site(model, samples, target_index):
    samples = tf.cast(samples, tf.int32)
    snake_samples = tf.gather(samples, model.scan_indices, axis=1)
    batch_size = int(samples.shape[0])
    previous_spin = tf.zeros((batch_size, 2), tf.float32)
    states = model._zero_states(batch_size)
    hidden_frontier = [
        tf.zeros((batch_size, model.units), tf.float32)
        for _ in range(model.L)
    ]
    spin_frontier = [
        tf.zeros((batch_size, 2), tf.float32) for _ in range(model.L)
    ]
    first_spin_frontier = [
        tf.zeros((batch_size, 2), tf.float32) for _ in range(model.L)
    ]
    first_hidden_frontier = [
        tf.zeros((batch_size, model.units), tf.float32)
        for _ in range(model.L)
    ]
    for index in range(target_index + 1):
        x = int(model._physical_x(tf.constant(index)).numpy())
        row = index // model.L
        hidden, new_states = model.cell(
            model._horizontal_spin(tf.constant(index), previous_spin),
            [states[0] + hidden_frontier[x], *states[1:]],
            spin_frontier[x],
            model._vertical_boundary_value(
                tf.constant(row), first_spin_frontier[x]
            ),
            model._vertical_boundary_value(
                tf.constant(row), first_hidden_frontier[x]
            ),
            training=False,
        )
        hidden_frontier[x] = hidden
        if index == target_index:
            return model._site_logits(hidden), model._site_phases(hidden)
        spin = snake_samples[:, index]
        current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
        if row == 0:
            first_spin_frontier[x] = current_spin
            first_hidden_frontier[x] = hidden
        spin_frontier[x] = current_spin
        previous_spin = current_spin
        states = new_states
    raise AssertionError("target index was not reached")


def weighted_loss(model, states, weights):
    log_probabilities, log_amplitudes = model.log_probsamps(states)
    return tf.reduce_sum(weights * log_probabilities) + tf.reduce_sum(
        weights * tf.math.imag(log_amplitudes)
    )


def test_locked_protocol_sources_capacity_and_controls():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert ETA_INITIAL_VALUE == 0.0
    assert FORGET_BIAS_INITIAL_VALUE == 0.5
    sources = verified_sources()
    assert len(sources) == len(EXPECTED_SOURCE_HASHES) + 5
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parent_parameter_count"] == PARENT_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_parent"] == 1
    assert protocol["parameter_difference_vs_moss"] == 132
    assert protocol["isolated_change"]["trainable_parameters_added"] == 1
    assert protocol["isolated_change"]["eta_shape"] == []
    assert protocol["isolated_change"]["eta_initial_value"] == 0.0
    assert "candidate_kan_scale * kan_logit" in protocol[
        "isolated_change"
    ]["equations"]["effective_candidate_logit"]
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spin_parity"] is False
    assert protocol["global_spin_flip_z2"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    model = build_model()
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    eta_variables = [
        variable
        for variable in model.trainable_variables
        if variable.path.endswith(ETA_SUFFIX)
    ]
    assert len(eta_variables) == 1
    assert tuple(eta_variables[0].shape) == ()
    assert float(eta_variables[0].numpy()) == 0.0


def test_eta_is_only_new_tensor_and_initial_parent_function_is_exact():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = MainCandidateTanhResidualNQS(2, 8, 101)
    assert variant.parameter_count == parent.parameter_count + 1
    parent_variables = variable_map(parent)
    variant_variables = variable_map(variant, omit_eta=True)
    assert parent_variables.keys() == variant_variables.keys()
    for path, parent_variable in parent_variables.items():
        np.testing.assert_array_equal(
            variant_variables[path].numpy(), parent_variable.numpy()
        )

    bias = variant.cell.bias.numpy()
    np.testing.assert_array_equal(bias[:8], np.zeros((8,), np.float32))
    np.testing.assert_array_equal(
        bias[8:16], np.full((8,), 0.5, np.float32)
    )
    np.testing.assert_array_equal(bias[16:], np.zeros((8,), np.float32))
    assert float(variant.cell.candidate_kan_scale.numpy()) == 0.0
    assert float(variant.cell.kan_cell_write_scale.numpy()) == 0.0
    assert float(variant.cell.main_candidate_tanh_residual_scale.numpy()) == 0.0

    arguments = cell_inputs()
    parent_cell = parent.cell(*arguments, training=False)
    variant_cell = variant.cell(*arguments, training=False)
    np.testing.assert_array_equal(parent_cell[0].numpy(), variant_cell[0].numpy())
    for parent_state, variant_state in zip(parent_cell[1], variant_cell[1]):
        np.testing.assert_array_equal(parent_state.numpy(), variant_state.numpy())

    states = all_binary_states(4)
    parent_values = parent.log_probsamps(states)
    variant_values = variant.log_probsamps(states)
    np.testing.assert_array_equal(
        parent_values[0].numpy(), variant_values[0].numpy()
    )
    np.testing.assert_array_equal(
        parent_values[1].numpy(), variant_values[1].numpy()
    )
    tf.random.set_seed(777)
    parent_samples = parent.sample(64)
    tf.random.set_seed(777)
    variant_samples = variant.sample(64)
    np.testing.assert_array_equal(parent_samples.numpy(), variant_samples.numpy())


def test_nonzero_eta_adds_exact_signed_residual_from_same_effective_z():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = MainCandidateTanhResidualNQS(2, 8, 101)
    alpha = np.float32(0.31)
    beta = np.float32(-0.17)
    eta = np.float32(0.27)
    parent.cell.candidate_kan_scale.assign(alpha)
    variant.cell.candidate_kan_scale.assign(alpha)
    parent.cell.kan_cell_write_scale.assign(beta)
    variant.cell.kan_cell_write_scale.assign(beta)
    variant.cell.main_candidate_tanh_residual_scale.assign(eta)
    arguments = cell_inputs()
    input_gate, candidate_logit, kan_logit, effective_z = candidate_terms(
        variant.cell, *arguments
    )
    assert not np.allclose(
        effective_z.numpy(), candidate_logit.numpy(), rtol=0.0, atol=1e-7
    )
    assert not np.allclose(effective_z.numpy(), kan_logit.numpy())
    expected_residual = eta * input_gate * tf.tanh(effective_z)
    assert np.any(expected_residual.numpy() < 0.0)
    assert np.any(expected_residual.numpy() > 0.0)

    parent_values = parent.cell(*arguments, training=False)
    variant_values = variant.cell(*arguments, training=False)
    np.testing.assert_allclose(
        variant_values[1][1].numpy() - parent_values[1][1].numpy(),
        expected_residual.numpy(),
        rtol=1e-6,
        atol=1e-7,
    )
    for parent_state, variant_state in zip(
        parent_values[1][2:], variant_values[1][2:]
    ):
        np.testing.assert_array_equal(parent_state.numpy(), variant_state.numpy())


def test_eta_zero_preserves_common_gradients_and_eta_gradient_is_live():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = MainCandidateTanhResidualNQS(2, 8, 101)
    states = all_binary_states(4)
    weights = tf.linspace(-0.73, 1.19, 16)
    with tf.GradientTape() as parent_tape:
        parent_loss = weighted_loss(parent, states, weights)
    parent_gradients = parent_tape.gradient(
        parent_loss, parent.trainable_variables
    )
    with tf.GradientTape() as variant_tape:
        variant_loss = weighted_loss(variant, states, weights)
    variant_gradients = variant_tape.gradient(
        variant_loss, variant.trainable_variables
    )
    parent_by_path = dict(
        zip((v.path for v in parent.trainable_variables), parent_gradients)
    )
    variant_by_path = dict(
        zip((v.path for v in variant.trainable_variables), variant_gradients)
    )
    for path, parent_gradient in parent_by_path.items():
        variant_gradient = variant_by_path[path]
        assert parent_gradient is not None
        assert variant_gradient is not None
        np.testing.assert_allclose(
            variant_gradient.numpy(),
            parent_gradient.numpy(),
            rtol=1e-6,
            atol=1e-6,
        )
    eta_gradient = next(
        gradient
        for variable, gradient in zip(
            variant.trainable_variables, variant_gradients
        )
        if variable.path.endswith(ETA_SUFFIX)
    )
    assert eta_gradient is not None
    assert np.isfinite(float(eta_gradient.numpy()))
    assert abs(float(eta_gradient.numpy())) > 1e-8


def test_normalization_batch_permutation_and_future_causality():
    model = MainCandidateTanhResidualNQS(2, 8, 101)
    states = all_binary_states(4)
    log_probabilities, log_amplitudes = model.log_probsamps(states)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(log_probabilities)).numpy(),
        1.0,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tf.math.real(log_amplitudes).numpy(),
        (0.5 * log_probabilities).numpy(),
        atol=1e-6,
    )
    singleton = model.log_probsamps(states[:1])
    np.testing.assert_allclose(
        log_probabilities[:1].numpy(), singleton[0].numpy(), atol=1e-6
    )
    np.testing.assert_allclose(
        log_amplitudes[:1].numpy(), singleton[1].numpy(), atol=1e-6
    )
    permutation = tf.range(15, -1, -1)
    inverse = tf.argsort(permutation)
    permuted = model.log_probsamps(tf.gather(states, permutation))
    np.testing.assert_allclose(
        log_probabilities.numpy(),
        tf.gather(permuted[0], inverse).numpy(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        log_amplitudes.numpy(),
        tf.gather(permuted[1], inverse).numpy(),
        atol=1e-6,
    )
    snake_a = tf.constant([[0, 1, 0, 0]], tf.int32)
    snake_b = tf.constant([[0, 1, 1, 1]], tf.int32)
    physical_a = tf.gather(snake_a, model.inverse_scan_indices, axis=1)
    physical_b = tf.gather(snake_b, model.inverse_scan_indices, axis=1)
    conditional_a = conditional_before_site(model, physical_a, 2)
    conditional_b = conditional_before_site(model, physical_b, 2)
    np.testing.assert_array_equal(
        conditional_a[0].numpy(), conditional_b[0].numpy()
    )
    np.testing.assert_array_equal(
        conditional_a[1].numpy(), conditional_b[1].numpy()
    )


def test_vmc_update_large_batch_checkpoint_and_clean_import(tmp_path):
    model = MainCandidateTanhResidualNQS(2, 8, 101)
    eta_before = float(model.cell.main_candidate_tanh_residual_scale.numpy())
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    eta_after = float(model.cell.main_candidate_tanh_residual_scale.numpy())
    assert eta_after != eta_before
    assert np.isfinite(eta_after)
    assert all(
        np.all(np.isfinite(variable.numpy()))
        for variable in model.trainable_variables
    )

    repeated = tf.zeros((20_000, 4), tf.float32)
    large = model.log_probsamps(repeated)
    assert large[0].shape == (20_000,)
    assert large[1].shape == (20_000,)
    assert np.all(np.isfinite(large[0].numpy()))
    assert np.all(np.isfinite(large[1].numpy()))

    checkpoint_path = tf.train.Checkpoint(
        model=model, optimizer=optimizer
    ).save(str(tmp_path / "model"))
    restored = MainCandidateTanhResidualNQS(2, 8, 101)
    restored_optimizer = tf.keras.optimizers.Adam(5e-4)
    restored_optimizer.build(restored.trainable_variables)
    status = tf.train.Checkpoint(
        model=restored, optimizer=restored_optimizer
    ).restore(checkpoint_path)
    status.assert_consumed()
    states = all_binary_states(4)
    expected = model.log_probsamps(states)
    actual = restored.log_probsamps(states)
    np.testing.assert_array_equal(expected[0].numpy(), actual[0].numpy())
    np.testing.assert_array_equal(expected[1].numpy(), actual[1].numpy())
    assert (
        float(restored.cell.main_candidate_tanh_residual_scale.numpy())
        == eta_after
    )

    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["TF_CPP_MIN_LOG_LEVEL"] = "3"
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(PROJECT)!r}); "
        "import main_candidate_residual_model; import run_experiment; "
        "m=main_candidate_residual_model.build_model(10,128,101); "
        "print(m.parameter_count, "
        "tuple(m.cell.main_candidate_tanh_residual_scale.shape), "
        "float(m.cell.main_candidate_tanh_residual_scale.numpy()))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.stdout.strip().endswith("60476 () 0.0")

    runtime = "\n".join(
        (PROJECT / name).read_text()
        for name in (
            "main_candidate_residual_model.py",
            "protocol.py",
            "run_experiment.py",
        )
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime
    assert "final_main_candidate_tanh_residual_scale" in runtime
