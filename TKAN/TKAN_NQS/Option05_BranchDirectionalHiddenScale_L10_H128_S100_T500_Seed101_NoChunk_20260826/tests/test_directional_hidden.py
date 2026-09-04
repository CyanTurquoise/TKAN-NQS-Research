"""Contracts for branchwise vertical-hidden direction scales."""

import numpy as np
import tensorflow as tf

from directional_hidden_model import (
    BranchDirectionalHiddenScaleNQS,
    DirectionalVerticalSpinBranchNQS,
    build_model,
)
from protocol import EXPECTED_PARAMETER_COUNT, experiment_protocol
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def test_protocol_sources_capacity_and_unit_scales():
    sources = verified_sources()
    assert len(sources) == 16
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_moss"] == 91
    assert protocol["isolated_change"]["trainable_parameters_added"] == 5
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    model = build_model()
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    assert tuple(model.cell.branch_vertical_hidden_scale.shape) == (5,)
    np.testing.assert_array_equal(
        model.cell.branch_vertical_hidden_scale.numpy(),
        np.ones(5, np.float32),
    )


def test_parent_variables_and_initial_wavefunction_exact():
    parent = DirectionalVerticalSpinBranchNQS(2, 8, 101)
    variant = BranchDirectionalHiddenScaleNQS(2, 8, 101)
    variant_common = [
        *variant.trainable_variables[:4],
        *variant.trainable_variables[5:],
    ]
    assert len(parent.trainable_variables) == len(variant_common)
    for parent_variable, variant_variable in zip(
        parent.trainable_variables, variant_common
    ):
        assert parent_variable.shape == variant_variable.shape
        np.testing.assert_allclose(
            parent_variable.numpy(), variant_variable.numpy(), rtol=0.0, atol=0.0
        )
    states = all_binary_states(4)
    parent_values = parent.log_probsamps(states)
    variant_values = variant.log_probsamps(states)
    np.testing.assert_allclose(
        parent_values[0].numpy(), variant_values[0].numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        parent_values[1].numpy(), variant_values[1].numpy(), rtol=0.0, atol=0.0
    )


def test_assigned_direction_scales_change_branch_path_not_affine_cell_content():
    parent = DirectionalVerticalSpinBranchNQS(2, 8, 101)
    variant = BranchDirectionalHiddenScaleNQS(2, 8, 101)
    context_kernel = tf.ones((5, 8, 4), tf.float32)
    parent.cell.branch_hidden_context_kernel.assign(context_kernel)
    variant.cell.branch_hidden_context_kernel.assign(context_kernel)
    variant.cell.branch_vertical_hidden_scale.assign(tf.zeros((5,), tf.float32))
    inputs = tf.constant([[1.0, 0.0]], tf.float32)
    upper_spin = tf.constant([[0.0, 1.0]], tf.float32)
    upper_hidden = tf.ones((1, 8), tf.float32)
    chain_hidden = 2.0 * tf.ones((1, 8), tf.float32)
    states = [
        chain_hidden + upper_hidden,
        tf.ones((1, 8), tf.float32),
        *[tf.ones((1, 8), tf.float32) for _ in range(5)],
    ]
    parent_hidden, parent_states = parent.cell(
        inputs, states, upper_spin, training=False
    )
    variant_hidden, variant_states = variant.cell(
        inputs, states, upper_spin, upper_hidden, training=False
    )
    np.testing.assert_allclose(
        parent_states[1].numpy(), variant_states[1].numpy(), rtol=0.0, atol=0.0
    )
    assert not np.allclose(parent_hidden.numpy(), variant_hidden.numpy())
    assert any(
        not np.allclose(parent_branch.numpy(), variant_branch.numpy())
        for parent_branch, variant_branch in zip(
            parent_states[2:], variant_states[2:]
        )
    )


def test_normalization_batch_independence_and_permutation():
    model = BranchDirectionalHiddenScaleNQS(2, 8, 101)
    states = all_binary_states(4)
    logp, logpsi = model.log_probsamps(states)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(logp)).numpy(), 1.0, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        tf.math.real(logpsi).numpy(), (0.5 * logp).numpy(), atol=1e-6
    )
    singleton = model.log_probsamps(states[:1])
    np.testing.assert_allclose(logp[:1].numpy(), singleton[0].numpy(), atol=1e-6)
    np.testing.assert_allclose(logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6)
    permutation = tf.range(15, -1, -1)
    inverse = tf.argsort(permutation)
    permuted = model.log_probsamps(tf.gather(states, permutation))
    np.testing.assert_allclose(
        logp.numpy(), tf.gather(permuted[0], inverse).numpy(), atol=1e-6
    )
    np.testing.assert_allclose(
        logpsi.numpy(), tf.gather(permuted[1], inverse).numpy(), atol=1e-6
    )


def test_two_updates_activate_scales_and_large_scoring_is_finite():
    model = BranchDirectionalHiddenScaleNQS(2, 8, 101)
    scales = model.cell.branch_vertical_hidden_scale
    optimizer = tf.keras.optimizers.Adam(5e-4)
    train_step = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )
    first = train_step()
    second = train_step()
    assert all(
        np.all(np.isfinite(value.numpy())) for value in (*first, *second)
    )
    assert np.any(scales.numpy() != 1.0)
    assert np.all(np.isfinite(scales.numpy()))
    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))
