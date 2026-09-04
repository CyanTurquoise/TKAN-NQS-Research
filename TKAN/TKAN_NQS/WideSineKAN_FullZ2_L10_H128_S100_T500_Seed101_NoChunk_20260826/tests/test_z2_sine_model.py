"""Algebraic, cell, and autoregressive contracts for full-Z2 wide SineKAN."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from z2_sine_model import (
    FullZ2WideSineTKANNQS,
    Z2SineKANLayer,
    project_z2_bias,
    project_z2_matrix,
    project_z2_sine_kernel,
    swap_z2_pairs,
)


PROJECT = Path(__file__).resolve().parents[1]
PARENT_PROJECT = (
    PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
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
    for index in range(target_index + 1):
        hidden, states = model.cell(previous_spin, states, training=False)
        if index == target_index:
            return model._site_logits(hidden), model._site_phases(hidden)
        spin = snake_samples[:, index]
        previous_spin = tf.one_hot(spin, 2, dtype=tf.float32)
    raise AssertionError("target site was not reached")


def test_matrix_bias_and_sine_kernel_reynolds_projectors():
    raw = tf.random.stateless_normal((8, 12), seed=(3, 5))
    projected = project_z2_matrix(raw)
    np.testing.assert_array_equal(project_z2_matrix(projected), projected)
    inputs = tf.random.stateless_normal((7, 8), seed=(7, 11))
    np.testing.assert_allclose(
        tf.matmul(swap_z2_pairs(inputs), projected),
        swap_z2_pairs(tf.matmul(inputs, projected)),
        rtol=1e-6,
        atol=2e-6,
    )

    bias = tf.random.stateless_normal((12,), seed=(13, 17))
    invariant_bias = project_z2_bias(bias)
    np.testing.assert_array_equal(project_z2_bias(invariant_bias), invariant_bias)
    np.testing.assert_array_equal(swap_z2_pairs(invariant_bias), invariant_bias)

    sine_raw = tf.random.stateless_normal((32, 8), seed=(19, 23))
    sine_projected = project_z2_sine_kernel(sine_raw, 4, 8, 8)
    features = tf.random.stateless_normal((6, 4, 8), seed=(29, 31))
    swapped_features = swap_z2_pairs(tf.transpose(features, (0, 2, 1)))
    swapped_features = tf.transpose(swapped_features, (0, 2, 1))
    np.testing.assert_allclose(
        tf.matmul(tf.reshape(swapped_features, (6, -1)), sine_projected),
        swap_z2_pairs(tf.matmul(tf.reshape(features, (6, -1)), sine_projected)),
        rtol=1e-6,
        atol=2e-6,
    )


def test_all_five_sine_branches_are_pair_equivariant():
    model = FullZ2WideSineTKANNQS(2, 8, 101)
    assert len(model.cell.branches) == 5
    inputs = tf.random.stateless_normal((11, 4), seed=(37, 41))
    for branch in model.cell.branches:
        assert isinstance(branch, Z2SineKANLayer)
        assert branch.grid_size == 8
        np.testing.assert_array_equal(branch.phase[0::2], branch.phase[1::2])
        np.testing.assert_allclose(
            branch(swap_z2_pairs(inputs)),
            swap_z2_pairs(branch(inputs)),
            rtol=1e-5,
            atol=1e-5,
        )


def test_complete_cell_transition_is_equivariant():
    model = FullZ2WideSineTKANNQS(2, 8, 101)
    batch = 5
    inputs = tf.random.stateless_normal((batch, 2), seed=(43, 47))
    states = [
        tf.random.stateless_normal((batch, 8), seed=(53 + index, 59))
        for index in range(7)
    ]
    expected_hidden, expected_states = model.cell(inputs, states, training=False)
    actual_hidden, actual_states = model.cell(
        swap_z2_pairs(inputs),
        [swap_z2_pairs(state) for state in states],
        training=False,
    )
    np.testing.assert_allclose(
        actual_hidden, swap_z2_pairs(expected_hidden), rtol=1e-5, atol=1e-5
    )
    for actual, expected in zip(actual_states, expected_states):
        np.testing.assert_allclose(
            actual, swap_z2_pairs(expected), rtol=1e-5, atol=1e-5
        )


def test_counts_initialization_and_parent_raw_tensor_shapes():
    small = FullZ2WideSineTKANNQS(2, 8, 101)
    assert small.raw_parameter_count == small.analytical_raw_parameter_count == 2_388
    assert small.effective_parameter_count == 1_194
    np.testing.assert_array_equal(
        small.cell.bias[8:16], np.ones((8,), np.float32)
    )
    full = FullZ2WideSineTKANNQS(1, 128, 101)
    assert full.raw_parameter_count == full.analytical_raw_parameter_count == 57_828
    assert full.effective_parameter_count == 28_914

    module_name = "locked_wide_sine_parent_for_full_z2_contract"
    sys.path.insert(0, str(PARENT_PROJECT))
    try:
        spec = importlib.util.spec_from_file_location(
            module_name, PARENT_PROJECT / "model.py"
        )
        parent_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(parent_module)
    finally:
        sys.path.pop(0)
    parent = parent_module.build_model("option_05_wide_sine", 2, 8, 101)
    parent_shapes = sorted(str(tuple(variable.shape)) for variable in parent.trainable_variables)
    z2_shapes = sorted(str(tuple(variable.shape)) for variable in small.trainable_variables)
    assert parent.parameter_count == small.raw_parameter_count
    assert parent_shapes == z2_shapes


def test_exhaustive_l2_normalization_flip_invariance_and_not_reversal():
    model = FullZ2WideSineTKANNQS(2, 8, 101)
    states = all_binary_states(4)
    flipped = 1.0 - states
    reversed_sites = tf.reverse(states, axis=(1,))
    assert np.any(flipped.numpy() != reversed_sites.numpy())
    assert model.group_action == "fixed_site_bitwise_complement"

    log_probability, log_psi = model.log_probsamps(states)
    flipped_probability, flipped_log_psi = model.log_probsamps(flipped)
    reversed_probability, reversed_log_psi = model.log_probsamps(reversed_sites)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(log_probability)), 1.0, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        tf.math.real(log_psi), 0.5 * log_probability, rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        flipped_probability, log_probability, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(flipped_log_psi, log_psi, rtol=1e-5, atol=1e-5)
    reversal_violation = tf.maximum(
        tf.reduce_max(tf.abs(reversed_probability - log_probability)),
        tf.reduce_max(tf.abs(reversed_log_psi - log_psi)),
    )
    assert float(reversal_violation) > 1e-5


def test_batch_independence_permutation_sampling_and_causality():
    model = FullZ2WideSineTKANNQS(2, 8, 101)
    states = all_binary_states(4)
    full = model.log_probsamps(states)
    singleton = model.log_probsamps(states[5:6])
    np.testing.assert_allclose(singleton[0], full[0][5:6], atol=1e-6)
    np.testing.assert_allclose(singleton[1], full[1][5:6], atol=1e-6)

    permutation = tf.constant([7, 1, 12, 3, 15, 0, 9, 5, 10, 2, 14, 6, 11, 4, 13, 8])
    inverse = tf.argsort(permutation)
    permuted = model.log_probsamps(tf.gather(states, permutation))
    np.testing.assert_allclose(full[0], tf.gather(permuted[0], inverse), atol=1e-6)
    np.testing.assert_allclose(full[1], tf.gather(permuted[1], inverse), atol=1e-6)

    samples = model.sample(7)
    assert samples.shape == (7, 4)
    assert set(np.unique(samples.numpy())).issubset({0.0, 1.0})

    snake_a = tf.constant([[0, 1, 0, 0]], tf.int32)
    snake_b = tf.constant([[0, 1, 1, 1]], tf.int32)
    physical_a = tf.gather(snake_a, model.inverse_scan_indices, axis=1)
    physical_b = tf.gather(snake_b, model.inverse_scan_indices, axis=1)
    conditional_a = conditional_before_site(model, physical_a, 2)
    conditional_b = conditional_before_site(model, physical_b, 2)
    np.testing.assert_array_equal(conditional_a[0], conditional_b[0])
    np.testing.assert_array_equal(conditional_a[1], conditional_b[1])


def test_every_raw_trainable_tensor_receives_finite_gradient():
    model = FullZ2WideSineTKANNQS(2, 8, 101)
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
