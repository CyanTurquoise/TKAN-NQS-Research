"""Contracts for causal horizontal- and vertical-wrap branch-spin paths."""

import numpy as np
import tensorflow as tf

from periodic_spin_models import (
    ARM_MODELS,
    HorizontalWrapSpinNQS,
    RowTurnSpinResetNQS,
    VerticalWrapSpinNQS,
    build_model,
)
from protocol import EXPECTED_PARAMETER_COUNT, experiment_protocol
from run_arm import HeisenbergHamiltonian, make_train_step, verified_sources


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def test_protocol_sources_capacity_and_zero_boundary_kernels():
    sources = verified_sources()
    assert len(sources) == 17
    for arm_id in ARM_MODELS:
        protocol = experiment_protocol(arm_id, sources)
        assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
        assert protocol["parameter_difference_vs_moss"] == 126
        assert protocol["isolated_change"]["trainable_parameters_added"] == 40
        assert protocol["apply_marshall_sign"] is False
        assert protocol["chunking"] is False
        model = build_model(arm_id)
        assert model.parameter_count == EXPECTED_PARAMETER_COUNT
        np.testing.assert_array_equal(
            model.cell.branch_boundary_spin_kernel.numpy(),
            np.zeros((5, 2, 4), np.float32),
        )


def test_parent_variables_and_initial_wavefunctions_exact():
    states = all_binary_states(4)
    for model_class in ARM_MODELS.values():
        parent = RowTurnSpinResetNQS(2, 8, 101)
        variant = model_class(2, 8, 101)
        variant_common = [
            *variant.trainable_variables[:4],
            *variant.trainable_variables[5:],
        ]
        assert len(parent.trainable_variables) == len(variant_common)
        for parent_variable, variant_variable in zip(
            parent.trainable_variables, variant_common
        ):
            np.testing.assert_allclose(
                parent_variable.numpy(), variant_variable.numpy(), rtol=0.0, atol=0.0
            )
        parent_values = parent.log_probsamps(states)
        variant_values = variant.log_probsamps(states)
        np.testing.assert_allclose(
            parent_values[0].numpy(), variant_values[0].numpy(), rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(
            parent_values[1].numpy(), variant_values[1].numpy(), rtol=0.0, atol=0.0
        )


def test_boundary_activation_indices_and_assigned_cell_route():
    horizontal = HorizontalWrapSpinNQS(3, 8, 101)
    vertical = VerticalWrapSpinNQS(3, 8, 101)
    sentinel = tf.constant([[0.0, 1.0]], tf.float32)
    horizontal_active = [
        bool(tf.reduce_any(tf.not_equal(horizontal._horizontal_boundary_spin(tf.constant(i), sentinel), 0.0)).numpy())
        for i in range(9)
    ]
    vertical_active = [
        bool(tf.reduce_any(tf.not_equal(vertical._vertical_boundary_spin(tf.constant(row), sentinel), 0.0)).numpy())
        for row in range(3)
    ]
    assert horizontal_active == [False, False, True, False, False, True, False, False, True]
    assert vertical_active == [False, False, True]

    parent = RowTurnSpinResetNQS(2, 8, 101)
    variant = HorizontalWrapSpinNQS(2, 8, 101)
    variant.cell.branch_boundary_spin_kernel.assign(tf.ones((5, 2, 4), tf.float32))
    inputs = tf.constant([[1.0, 0.0]], tf.float32)
    upper = tf.constant([[0.0, 1.0]], tf.float32)
    states = [
        tf.ones((1, 8), tf.float32),
        tf.ones((1, 8), tf.float32),
        *[tf.ones((1, 8), tf.float32) for _ in range(5)],
    ]
    parent_hidden, parent_states = parent.cell(inputs, states, upper, training=False)
    variant_hidden, variant_states = variant.cell(inputs, states, upper, sentinel, training=False)
    np.testing.assert_allclose(parent_states[1].numpy(), variant_states[1].numpy(), rtol=0.0, atol=0.0)
    assert not np.allclose(parent_hidden.numpy(), variant_hidden.numpy())


def test_normalization_batch_independence_and_permutation():
    states = all_binary_states(4)
    permutation = tf.range(15, -1, -1)
    inverse = tf.argsort(permutation)
    for model_class in ARM_MODELS.values():
        model = model_class(2, 8, 101)
        logp, logpsi = model.log_probsamps(states)
        np.testing.assert_allclose(tf.reduce_sum(tf.exp(logp)).numpy(), 1.0, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(tf.math.real(logpsi).numpy(), (0.5 * logp).numpy(), atol=1e-6)
        singleton = model.log_probsamps(states[:1])
        np.testing.assert_allclose(logp[:1].numpy(), singleton[0].numpy(), atol=1e-6)
        np.testing.assert_allclose(logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6)
        permuted = model.log_probsamps(tf.gather(states, permutation))
        np.testing.assert_allclose(logp.numpy(), tf.gather(permuted[0], inverse).numpy(), atol=1e-6)
        np.testing.assert_allclose(logpsi.numpy(), tf.gather(permuted[1], inverse).numpy(), atol=1e-6)


def test_updates_activate_boundary_kernels_and_large_scoring_is_finite():
    for model_class in ARM_MODELS.values():
        model = model_class(2, 8, 101)
        kernel = model.cell.branch_boundary_spin_kernel
        optimizer = tf.keras.optimizers.Adam(5e-4)
        outputs = make_train_step(model, HeisenbergHamiltonian(2), optimizer, samples_per_step=4)()
        assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
        assert np.any(kernel.numpy() != 0.0)
        repeated = tf.zeros((20_000, 4), tf.float32)
        logp, logpsi = model.log_probsamps(repeated)
        assert logp.shape == (20_000,)
        assert logpsi.shape == (20_000,)
        assert np.all(np.isfinite(logp.numpy()))
        assert np.all(np.isfinite(logpsi.numpy()))
