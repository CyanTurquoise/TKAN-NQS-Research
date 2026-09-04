"""Contracts for the learned causal upper-cell carry."""

import numpy as np
import tensorflow as tf

from protocol import EXPECTED_PARAMETER_COUNT, experiment_protocol
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources
from vertical_cell_model import RowTurnSpinResetNQS, VerticalCellScaleNQS, build_model


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def test_protocol_sources_capacity_and_zero_scale():
    sources = verified_sources()
    assert len(sources) == 17
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_moss"] == 87
    assert protocol["isolated_change"]["trainable_parameters_added"] == 1
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    model = build_model()
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    assert tuple(model.vertical_cell_scale.shape) == ()
    assert float(model.vertical_cell_scale.numpy()) == 0.0


def test_parent_variables_and_initial_wavefunction_exact():
    parent = RowTurnSpinResetNQS(2, 8, 101)
    variant = VerticalCellScaleNQS(2, 8, 101)
    assert len(variant.trainable_variables) == len(parent.trainable_variables) + 1
    for parent_variable, variant_variable in zip(
        parent.trainable_variables, variant.trainable_variables[:-1]
    ):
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


def test_nonzero_scale_activates_upper_cell_path():
    parent = RowTurnSpinResetNQS(2, 8, 101)
    variant = VerticalCellScaleNQS(2, 8, 101)
    variant.vertical_cell_scale.assign(1.0)
    states = all_binary_states(4)
    parent_values = parent.log_probsamps(states)
    variant_values = variant.log_probsamps(states)
    assert not np.allclose(parent_values[0].numpy(), variant_values[0].numpy())
    assert not np.allclose(parent_values[1].numpy(), variant_values[1].numpy())


def test_normalization_batch_independence_and_permutation():
    model = VerticalCellScaleNQS(2, 8, 101)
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


def test_update_learns_scale_and_large_scoring_is_finite():
    model = VerticalCellScaleNQS(2, 8, 101)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert float(model.vertical_cell_scale.numpy()) != 0.0
    assert np.isfinite(float(model.vertical_cell_scale.numpy()))
    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))
