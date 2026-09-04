"""Contracts for learned direction scaling on the vertical hidden shortcut."""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from protocol import EXPECTED_PARAMETER_COUNT, experiment_protocol
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources
from scaled_vertical_hidden_model import ScaledVerticalHiddenSnakeTKANNQS, build_model


PROJECT = Path(__file__).resolve().parents[1]
FIXED_SOURCE = PROJECT.parent / "Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825"
sys.path.insert(0, str(FIXED_SOURCE))
from vertical_hidden_model import VerticalHiddenSnakeTKANNQS  # noqa: E402
sys.path.pop(0)


def test_protocol_and_parameter_delta():
    assert len(verified_sources()) == 8
    protocol = experiment_protocol(verified_sources())
    assert protocol["isolated_change"]["trainable_parameters_added"] == 128
    assert protocol["apply_marshall_sign"] is False
    model = build_model()
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    assert model.vertical_hidden_scale.shape == (128,)
    np.testing.assert_array_equal(model.vertical_hidden_scale.numpy(), np.ones(128))


def test_initial_model_matches_fixed_vertical_hidden_exactly():
    fixed = VerticalHiddenSnakeTKANNQS(lattice_size=2, units=8, seed=101)
    scaled = ScaledVerticalHiddenSnakeTKANNQS(lattice_size=2, units=8, seed=101)
    assert len(scaled.trainable_variables) == len(fixed.trainable_variables) + 1
    for a, b in zip(fixed.trainable_variables, scaled.trainable_variables[:-1]):
        assert a.shape == b.shape
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=0.0, atol=0.0)
    states = tf.constant([[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]])
    fixed_values = fixed.log_probsamps(states)
    scaled_values = scaled.log_probsamps(states)
    np.testing.assert_allclose(fixed_values[0].numpy(), scaled_values[0].numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(fixed_values[1].numpy(), scaled_values[1].numpy(), rtol=1e-6, atol=1e-6)


def test_scale_zero_recovers_parent_state_input_and_scale_one_recovers_fixed():
    model = ScaledVerticalHiddenSnakeTKANNQS(lattice_size=2, units=8, seed=101)
    states = model._zero_states(2)
    vertical = tf.ones((2, 8), tf.float32)
    model.vertical_hidden_scale.assign(tf.zeros((8,), tf.float32))
    zero_mixed = model._mixed_states(states, vertical)
    np.testing.assert_allclose(zero_mixed[0].numpy(), states[0].numpy(), atol=0.0)
    model.vertical_hidden_scale.assign(tf.ones((8,), tf.float32))
    one_mixed = model._mixed_states(states, vertical)
    np.testing.assert_allclose(one_mixed[0].numpy(), (states[0] + vertical).numpy(), atol=0.0)


def test_normalization_batch_independence_and_finite_update():
    model = ScaledVerticalHiddenSnakeTKANNQS(lattice_size=2, units=8, seed=101)
    states = tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(16, dtype=tf.int32)[:, None] // (2 ** tf.range(4, dtype=tf.int32)[None, :]), 1
        ), tf.float32
    )
    logp, logpsi = model.log_probsamps(states)
    np.testing.assert_allclose(tf.reduce_sum(tf.exp(logp)).numpy(), 1.0, rtol=1e-5, atol=1e-5)
    singleton = model.log_probsamps(states[:1])
    np.testing.assert_allclose(logp[:1].numpy(), singleton[0].numpy(), atol=1e-6)
    np.testing.assert_allclose(logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6)
    hamiltonian = HeisenbergHamiltonian(2)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(model, hamiltonian, optimizer, samples_per_step=4)()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert not np.allclose(model.vertical_hidden_scale.numpy(), np.ones(8))
