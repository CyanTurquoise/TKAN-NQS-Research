"""Algebraic, cell, and autoregressive contracts for the full-Z2 model."""

import numpy as np
import tensorflow as tf

from z2_model import (
    FORGET_BIAS_INITIAL_VALUE,
    PROBABILITY_KERNEL_SCALE,
    FullZ2HalfBiasWinnerNQS,
    Z2SineKANLayer,
    project_z2_bias,
    project_z2_matrix,
    project_z2_sine_kernel,
    swap_z2_pairs,
)


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def conditional_before_site(model, samples, target_index):
    samples = tf.cast(samples, tf.int32)
    snake_samples = tf.gather(samples, model.scan_indices, axis=1)
    batch_size = int(samples.shape[0])
    previous_spin = tf.zeros((batch_size, 2), tf.float32)
    states = model._zero_states(batch_size)
    hidden_frontier = [
        tf.zeros((batch_size, model.units), tf.float32) for _ in range(model.L)
    ]
    spin_frontier = [
        tf.zeros((batch_size, 2), tf.float32) for _ in range(model.L)
    ]
    first_spin_frontier = [
        tf.zeros((batch_size, 2), tf.float32) for _ in range(model.L)
    ]
    first_hidden_frontier = [
        tf.zeros((batch_size, model.units), tf.float32) for _ in range(model.L)
    ]

    for index in range(target_index + 1):
        x = int(model._physical_x(tf.constant(index)).numpy())
        row = index // model.L
        vertical_hidden = hidden_frontier[x]
        vertical_spin = spin_frontier[x]
        first_spin = first_spin_frontier[x]
        first_hidden = first_hidden_frontier[x]
        hidden, new_states = model.cell(
            model._horizontal_spin(tf.constant(index), previous_spin),
            [states[0] + vertical_hidden, *states[1:]],
            vertical_spin,
            model._vertical_boundary_value(tf.constant(row), first_spin),
            model._vertical_boundary_value(tf.constant(row), first_hidden),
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
    raise AssertionError("target site was not reached")


def test_reynolds_projectors_are_idempotent_and_intertwine():
    raw = tf.random.stateless_normal((8, 12), seed=(3, 5))
    projected = project_z2_matrix(raw)
    np.testing.assert_array_equal(project_z2_matrix(projected), projected)

    inputs = tf.random.stateless_normal((7, 8), seed=(7, 11))
    expected = swap_z2_pairs(tf.matmul(inputs, projected))
    actual = tf.matmul(swap_z2_pairs(inputs), projected)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=2e-6)

    bias = tf.random.stateless_normal((12,), seed=(13, 17))
    projected_bias = project_z2_bias(bias)
    np.testing.assert_array_equal(project_z2_bias(projected_bias), projected_bias)
    np.testing.assert_array_equal(swap_z2_pairs(projected_bias), projected_bias)


def test_sine_feature_kernel_projection_intertwines_block_action():
    input_dim = 4
    grid_size = 8
    output_dim = 8
    raw = tf.random.stateless_normal(
        (input_dim * grid_size, output_dim), seed=(19, 23)
    )
    projected = project_z2_sine_kernel(raw, input_dim, grid_size, output_dim)
    features = tf.random.stateless_normal((6, input_dim, grid_size), seed=(29, 31))
    swapped_features = swap_z2_pairs(tf.transpose(features, (0, 2, 1)))
    swapped_features = tf.transpose(swapped_features, (0, 2, 1))
    expected = swap_z2_pairs(
        tf.matmul(tf.reshape(features, (6, -1)), projected)
    )
    actual = tf.matmul(tf.reshape(swapped_features, (6, -1)), projected)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=2e-6)


def test_every_sine_branch_is_exactly_pair_equivariant():
    model = FullZ2HalfBiasWinnerNQS(2, 8, 101)
    inputs = tf.random.stateless_normal((11, 4), seed=(37, 41))
    for branch in model.cell.branches:
        assert isinstance(branch, Z2SineKANLayer)
        np.testing.assert_array_equal(branch.phase[0::2], branch.phase[1::2])
        np.testing.assert_allclose(
            branch(swap_z2_pairs(inputs)),
            swap_z2_pairs(branch(inputs)),
            rtol=1e-5,
            atol=1e-5,
        )


def test_cell_transition_projects_every_context_path():
    model = FullZ2HalfBiasWinnerNQS(2, 8, 101)
    cell = model.cell
    cell.branch_hidden_context_kernel.assign(
        tf.random.stateless_normal(cell.branch_hidden_context_kernel.shape, seed=(43, 47))
    )
    cell.branch_vertical_spin_kernel.assign(
        tf.random.stateless_normal(cell.branch_vertical_spin_kernel.shape, seed=(53, 59))
    )
    cell.branch_boundary_spin_kernel.assign(
        tf.random.stateless_normal(cell.branch_boundary_spin_kernel.shape, seed=(61, 67))
    )
    cell.candidate_kan_scale.assign(0.23)
    cell.kan_cell_write_scale.assign(-0.17)
    cell.branch_vertical_wrap_hidden_scale.assign(
        tf.linspace(-0.2, 0.2, 5)
    )

    batch = 5
    inputs = tf.random.stateless_normal((batch, 2), seed=(71, 73))
    states = [
        tf.random.stateless_normal((batch, 8), seed=(79 + index, 83))
        for index in range(7)
    ]
    vertical_spin = tf.random.stateless_normal((batch, 2), seed=(89, 97))
    boundary_spin = tf.random.stateless_normal((batch, 2), seed=(101, 103))
    boundary_hidden = tf.random.stateless_normal((batch, 8), seed=(107, 109))

    expected_hidden, expected_states = cell(
        inputs,
        states,
        vertical_spin,
        boundary_spin,
        boundary_hidden,
        training=False,
    )
    actual_hidden, actual_states = cell(
        swap_z2_pairs(inputs),
        [swap_z2_pairs(state) for state in states],
        swap_z2_pairs(vertical_spin),
        swap_z2_pairs(boundary_spin),
        swap_z2_pairs(boundary_hidden),
        training=False,
    )
    np.testing.assert_allclose(
        actual_hidden, swap_z2_pairs(expected_hidden), rtol=1e-5, atol=1e-5
    )
    for actual, expected in zip(actual_states, expected_states):
        np.testing.assert_allclose(
            actual, swap_z2_pairs(expected), rtol=1e-5, atol=1e-5
        )


def test_parameter_counts_half_bias_and_probability_scale_contract():
    small = FullZ2HalfBiasWinnerNQS(2, 8, 101)
    assert small.raw_parameter_count == small.analytical_raw_parameter_count == 2_635
    assert small.effective_parameter_count == 1_321
    assert small.probability_head.kernel_scale == PROBABILITY_KERNEL_SCALE == 0.12
    np.testing.assert_array_equal(
        small.cell.bias[8:16], np.full((8,), FORGET_BIAS_INITIAL_VALUE, np.float32)
    )

    full = FullZ2HalfBiasWinnerNQS(1, 128, 101)
    assert full.raw_parameter_count == full.analytical_raw_parameter_count == 60_475
    assert full.effective_parameter_count == 30_241
    np.testing.assert_array_equal(
        full.cell.bias[128:256], np.full((128,), 0.5, np.float32)
    )


def test_exhaustive_l2_normalization_global_flip_and_reversal_distinction():
    model = FullZ2HalfBiasWinnerNQS(2, 8, 101)
    states = all_binary_states(4)
    flipped = 1.0 - states
    reversed_sites = tf.reverse(states, axis=(1,))
    assert np.any(flipped.numpy() != reversed_sites.numpy())
    assert model.group_action == "fixed_site_bitwise_complement"

    log_probability, log_psi = model.log_probsamps(states)
    flipped_log_probability, flipped_log_psi = model.log_probsamps(flipped)
    reversed_log_probability, reversed_log_psi = model.log_probsamps(reversed_sites)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(log_probability)), 1.0, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        tf.math.real(log_psi), 0.5 * log_probability, rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        flipped_log_probability, log_probability, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(flipped_log_psi, log_psi, rtol=1e-5, atol=1e-5)
    reversal_violation = tf.maximum(
        tf.reduce_max(tf.abs(reversed_log_probability - log_probability)),
        tf.reduce_max(tf.abs(reversed_log_psi - log_psi)),
    )
    assert float(reversal_violation) > 1e-5


def test_batch_independence_permutation_and_future_causality():
    model = FullZ2HalfBiasWinnerNQS(2, 8, 101)
    states = all_binary_states(4)
    singleton = model.log_probsamps(states[5:6])
    full = model.log_probsamps(states)
    np.testing.assert_allclose(singleton[0], full[0][5:6], atol=1e-6)
    np.testing.assert_allclose(singleton[1], full[1][5:6], atol=1e-6)

    permutation = tf.constant([7, 1, 12, 3, 15, 0, 9, 5, 10, 2, 14, 6, 11, 4, 13, 8])
    inverse = tf.argsort(permutation)
    permuted = model.log_probsamps(tf.gather(states, permutation))
    np.testing.assert_allclose(full[0], tf.gather(permuted[0], inverse), atol=1e-6)
    np.testing.assert_allclose(full[1], tf.gather(permuted[1], inverse), atol=1e-6)

    snake_a = tf.constant([[0, 1, 0, 0]], tf.int32)
    snake_b = tf.constant([[0, 1, 1, 1]], tf.int32)
    physical_a = tf.gather(snake_a, model.inverse_scan_indices, axis=1)
    physical_b = tf.gather(snake_b, model.inverse_scan_indices, axis=1)
    conditional_a = conditional_before_site(model, physical_a, 2)
    conditional_b = conditional_before_site(model, physical_b, 2)
    np.testing.assert_array_equal(conditional_a[0], conditional_b[0])
    np.testing.assert_array_equal(conditional_a[1], conditional_b[1])


def test_every_trainable_tensor_receives_finite_gradient():
    model = FullZ2HalfBiasWinnerNQS(2, 8, 101)
    states = all_binary_states(4)
    weights = tf.cast(tf.range(1, 17), tf.float32)
    with tf.GradientTape() as tape:
        log_probability, log_psi = model.log_probsamps(states)
        loss = tf.reduce_sum(weights * log_probability)
        loss += tf.reduce_sum((weights**2) * tf.math.imag(log_psi))
    gradients = tape.gradient(loss, model.trainable_variables)
    assert all(gradient is not None for gradient in gradients)
    assert all(
        bool(tf.reduce_all(tf.math.is_finite(gradient))) for gradient in gradients
    )
    assert float(tf.linalg.global_norm(gradients)) > 0.0
