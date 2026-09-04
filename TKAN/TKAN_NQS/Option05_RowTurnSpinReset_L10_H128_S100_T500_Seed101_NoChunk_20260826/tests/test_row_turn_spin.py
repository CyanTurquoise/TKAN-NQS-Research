"""Contracts for zeroing the unavailable horizontal spin at row turns."""

import numpy as np
import tensorflow as tf

from protocol import EXPECTED_PARAMETER_COUNT, experiment_protocol
from row_turn_spin_model import (
    DirectionalVerticalSpinBranchNQS,
    RowTurnSpinResetNQS,
    build_model,
)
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


def test_protocol_sources_parameters_and_exact_weights():
    sources = verified_sources()
    assert len(sources) == 16
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["isolated_change"]["trainable_parameters_added"] == 0
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT
    parent = DirectionalVerticalSpinBranchNQS(2, 8, 101)
    variant = RowTurnSpinResetNQS(2, 8, 101)
    assert len(parent.trainable_variables) == len(variant.trainable_variables)
    for parent_variable, variant_variable in zip(
        parent.trainable_variables, variant.trainable_variables
    ):
        np.testing.assert_allclose(
            parent_variable.numpy(), variant_variable.numpy(), rtol=0.0, atol=0.0
        )


def test_only_later_row_starts_zero_previous_spin():
    model = RowTurnSpinResetNQS(3, 8, 101)
    spin = tf.constant([[0.0, 1.0]], tf.float32)
    observed = [
        model._horizontal_spin(tf.constant(index), spin).numpy()
        for index in range(9)
    ]
    for index, value in enumerate(observed):
        expected = np.zeros((1, 2), np.float32) if index in (3, 6) else spin.numpy()
        np.testing.assert_array_equal(value, expected)


def test_normalization_batch_independence_and_permutation():
    model = RowTurnSpinResetNQS(2, 8, 101)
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


def test_full_update_and_large_scoring_are_finite():
    model = RowTurnSpinResetNQS(2, 8, 101)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))
