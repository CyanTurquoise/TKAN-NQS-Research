"""Contracts for the parameter-neutral causal vertical-spin ablation."""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from protocol import EXPECTED_PARAMETER_COUNT, LATTICE_SIZE, LEARNING_RATE, SEED, STEPS, TRAIN_SAMPLES, UNITS, experiment_protocol
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources
from vertical_spin_model import VerticalSpinSnakeTKANNQS, build_model


PROJECT = Path(__file__).resolve().parents[1]
SOURCE_MODEL = PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
sys.path.insert(0, str(SOURCE_MODEL))
from model import ExperimentalSnakeTKANNQS  # noqa: E402
sys.path.pop(0)


def test_locked_protocol_sources_and_capacity():
    assert (LATTICE_SIZE, UNITS, TRAIN_SAMPLES, STEPS, LEARNING_RATE, SEED) == (10, 128, 100, 500, 5e-4, 101)
    assert len(verified_sources()) == 10
    protocol = experiment_protocol(verified_sources())
    assert protocol["isolated_change"]["trainable_parameters_added"] == 0
    assert protocol["apply_marshall_sign"] is False
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT


def test_parameter_values_and_scan_match_parent():
    parent = ExperimentalSnakeTKANNQS(option_id="option_05_wide_sine", lattice_size=2, units=8, seed=101)
    variant = VerticalSpinSnakeTKANNQS(lattice_size=2, units=8, seed=101)
    assert len(parent.trainable_variables) == len(variant.trainable_variables)
    for a, b in zip(parent.trainable_variables, variant.trainable_variables):
        assert a.shape == b.shape
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_array_equal(parent.scan_indices.numpy(), variant.scan_indices.numpy())
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_mapping_first_row_identity_and_second_row_activation():
    model = VerticalSpinSnakeTKANNQS(lattice_size=3, units=8, seed=101)
    assert [int(model._physical_x(tf.constant(i)).numpy()) for i in range(9)] == [0, 1, 2, 2, 1, 0, 0, 1, 2]
    parent = ExperimentalSnakeTKANNQS(option_id="option_05_wide_sine", lattice_size=2, units=8, seed=101)
    variant = VerticalSpinSnakeTKANNQS(lattice_size=2, units=8, seed=101)
    states_a = parent._zero_states(1)
    states_b = variant._zero_states(1)
    previous_a = tf.zeros((1, 2), tf.float32)
    previous_b = tf.zeros((1, 2), tf.float32)
    frontier = [tf.zeros((1, 2), tf.float32) for _ in range(2)]
    spins = [0, 1, 0]
    for index in range(2):
        hidden_a, states_a = parent.cell(previous_a, states_a, training=False)
        hidden_b, states_b = variant.cell(previous_b + frontier[index], states_b, training=False)
        np.testing.assert_allclose(hidden_a.numpy(), hidden_b.numpy(), rtol=1e-6, atol=1e-6)
        current = tf.one_hot([spins[index]], 2, dtype=tf.float32)
        frontier[index] = current
        previous_a = current
        previous_b = current
    hidden_a, _ = parent.cell(previous_a, states_a, training=False)
    hidden_b, _ = variant.cell(previous_b + frontier[1], states_b, training=False)
    assert not np.allclose(hidden_a.numpy(), hidden_b.numpy())


def enumerate_l2():
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(16, dtype=tf.int32)[:, None] // (2 ** tf.range(4, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def test_normalization_batch_independence_and_permutation():
    model = VerticalSpinSnakeTKANNQS(lattice_size=2, units=8, seed=101)
    states = enumerate_l2()
    logp, logpsi = model.log_probsamps(states)
    np.testing.assert_allclose(tf.reduce_sum(tf.exp(logp)).numpy(), 1.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(tf.math.real(logpsi).numpy(), (0.5 * logp).numpy(), rtol=1e-6, atol=1e-6)
    singleton = model.log_probsamps(states[:1])
    np.testing.assert_allclose(logp[:1].numpy(), singleton[0].numpy(), atol=1e-6)
    np.testing.assert_allclose(logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6)
    permutation = tf.range(15, -1, -1)
    permuted = model.log_probsamps(tf.gather(states, permutation))
    inverse = tf.argsort(permutation)
    np.testing.assert_allclose(logp.numpy(), tf.gather(permuted[0], inverse).numpy(), atol=1e-6)
    np.testing.assert_allclose(logpsi.numpy(), tf.gather(permuted[1], inverse).numpy(), atol=1e-6)


def test_full_batch_update_and_large_scoring_are_finite():
    model = VerticalSpinSnakeTKANNQS(lattice_size=2, units=8, seed=101)
    hamiltonian = HeisenbergHamiltonian(2)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(model, hamiltonian, optimizer, samples_per_step=4)()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    logp, logpsi = model.log_probsamps(tf.zeros((20_000, 4), tf.float32))
    assert logp.shape == (20_000,) and logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy())) and np.all(np.isfinite(logpsi.numpy()))
