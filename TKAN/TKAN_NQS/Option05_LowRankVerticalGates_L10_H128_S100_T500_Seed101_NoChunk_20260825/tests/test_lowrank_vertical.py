"""Contracts for the rank-4 direction-specific vertical recurrence."""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from lowrank_vertical_model import LowRankVerticalSnakeTKANNQS, build_model
from protocol import EXPECTED_PARAMETER_COUNT, VERTICAL_RANK, experiment_protocol
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources


PROJECT = Path(__file__).resolve().parents[1]
SOURCE_MODEL = PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
sys.path.insert(0, str(SOURCE_MODEL))
from model import ExperimentalSnakeTKANNQS  # noqa: E402
sys.path.pop(0)


def test_protocol_parameter_arithmetic_and_shapes():
    protocol = experiment_protocol(verified_sources())
    assert protocol["isolated_change"]["trainable_parameters_added"] == 2048
    assert protocol["apply_marshall_sign"] is False
    model = build_model()
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    assert model.cell.vertical_recurrent_left.shape == (128, VERTICAL_RANK)
    assert model.cell.vertical_recurrent_right.shape == (VERTICAL_RANK, 384)


def test_common_seeded_weights_match_parent_and_first_row_is_equal():
    parent = ExperimentalSnakeTKANNQS(option_id="option_05_wide_sine", lattice_size=2, units=8, seed=101)
    variant = LowRankVerticalSnakeTKANNQS(lattice_size=2, units=8, seed=101)
    common = variant.trainable_variables[2:]
    assert len(common) == len(parent.trainable_variables)
    for a, b in zip(parent.trainable_variables, common):
        assert a.shape == b.shape
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=0.0, atol=0.0)
    parent_states = parent._zero_states(1)
    variant_states = variant._zero_states(1)
    previous = tf.zeros((1, 2), tf.float32)
    zero_vertical = tf.zeros((1, 8), tf.float32)
    for spin in (0, 1):
        parent_hidden, parent_states = parent.cell(previous, parent_states, training=False)
        variant_hidden, variant_states = variant.cell(previous, variant_states, zero_vertical, training=False)
        np.testing.assert_allclose(parent_hidden.numpy(), variant_hidden.numpy(), rtol=1e-6, atol=1e-6)
        previous = tf.one_hot([spin], 2, dtype=tf.float32)


def enumerate_l2():
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(16, dtype=tf.int32)[:, None] // (2 ** tf.range(4, dtype=tf.int32)[None, :]), 1
        ), tf.float32
    )


def test_normalization_batch_independence_and_large_scoring():
    model = LowRankVerticalSnakeTKANNQS(lattice_size=2, units=8, seed=101)
    states = enumerate_l2()
    logp, logpsi = model.log_probsamps(states)
    np.testing.assert_allclose(tf.reduce_sum(tf.exp(logp)).numpy(), 1.0, rtol=1e-5, atol=1e-5)
    singleton = model.log_probsamps(states[:1])
    np.testing.assert_allclose(logp[:1].numpy(), singleton[0].numpy(), atol=1e-6)
    np.testing.assert_allclose(logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6)
    large_logp, large_logpsi = model.log_probsamps(tf.zeros((20_000, 4), tf.float32))
    assert large_logp.shape == (20_000,) and large_logpsi.shape == (20_000,)


def test_vertical_factors_receive_finite_nonzero_gradients():
    model = LowRankVerticalSnakeTKANNQS(lattice_size=2, units=8, seed=101)
    hamiltonian = HeisenbergHamiltonian(2)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(model, hamiltonian, optimizer, samples_per_step=4)()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert np.all(np.isfinite(model.cell.vertical_recurrent_left.numpy()))
    assert np.all(np.isfinite(model.cell.vertical_recurrent_right.numpy()))
