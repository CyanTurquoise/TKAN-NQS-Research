"""Contracts for the parameter-neutral causal vertical-hidden ablation."""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from protocol import (
    EXPECTED_PARAMETER_COUNT,
    LATTICE_SIZE,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from run_experiment import (
    HeisenbergHamiltonian,
    make_train_step,
    verified_sources,
)
from vertical_hidden_model import VerticalHiddenSnakeTKANNQS, build_model


PROJECT = Path(__file__).resolve().parents[1]
SOURCE_MODEL = PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
sys.path.insert(0, str(SOURCE_MODEL))
from model import ExperimentalSnakeTKANNQS  # noqa: E402
sys.path.pop(0)


def test_locked_protocol_sources_and_no_added_capacity():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert len(verified_sources()) == 10
    protocol = experiment_protocol(verified_sources())
    assert protocol["isolated_change"]["trainable_parameters_added"] == 0
    assert protocol["apply_marshall_sign"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT


def test_parameter_shapes_values_and_scan_match_parent():
    parent = ExperimentalSnakeTKANNQS(
        option_id="option_05_wide_sine",
        lattice_size=2,
        units=8,
        seed=101,
    )
    variant = VerticalHiddenSnakeTKANNQS(
        lattice_size=2,
        units=8,
        seed=101,
    )
    assert len(parent.trainable_variables) == len(variant.trainable_variables)
    for parent_variable, variant_variable in zip(
        parent.trainable_variables, variant.trainable_variables
    ):
        assert parent_variable.shape == variant_variable.shape
        np.testing.assert_allclose(
            parent_variable.numpy(), variant_variable.numpy(), rtol=0.0, atol=0.0
        )
    np.testing.assert_array_equal(
        parent.scan_indices.numpy(), variant.scan_indices.numpy()
    )
    np.testing.assert_array_equal(
        parent.inverse_scan_indices.numpy(), variant.inverse_scan_indices.numpy()
    )
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_authoritative_frontier_x_mapping_for_even_and_odd_rows():
    model = VerticalHiddenSnakeTKANNQS(
        lattice_size=3,
        units=8,
        seed=101,
    )
    expected_x = [0, 1, 2, 2, 1, 0, 0, 1, 2]
    observed_x = [int(model._physical_x(tf.constant(i)).numpy()) for i in range(9)]
    assert observed_x == expected_x


def test_first_row_is_exact_parent_and_second_row_uses_vertical_hidden():
    parent = ExperimentalSnakeTKANNQS(
        option_id="option_05_wide_sine",
        lattice_size=2,
        units=8,
        seed=101,
    )
    variant = VerticalHiddenSnakeTKANNQS(
        lattice_size=2,
        units=8,
        seed=101,
    )
    spins = [0, 1, 0, 1]
    parent_states = parent._zero_states(1)
    variant_states = variant._zero_states(1)
    parent_previous_spin = tf.zeros((1, 2), tf.float32)
    variant_previous_spin = tf.zeros((1, 2), tf.float32)
    frontier = [tf.zeros((1, 8), tf.float32) for _ in range(2)]

    for index in range(2):
        parent_hidden, parent_states = parent.cell(
            parent_previous_spin, parent_states, training=False
        )
        variant_hidden, variant_states = variant.cell(
            variant_previous_spin,
            [variant_states[0] + frontier[index], *variant_states[1:]],
            training=False,
        )
        frontier[index] = variant_hidden
        np.testing.assert_allclose(
            parent_hidden.numpy(), variant_hidden.numpy(), rtol=1e-6, atol=1e-6
        )
        parent_previous_spin = tf.one_hot([spins[index]], 2, dtype=tf.float32)
        variant_previous_spin = tf.one_hot([spins[index]], 2, dtype=tf.float32)

    parent_hidden, _ = parent.cell(
        parent_previous_spin, parent_states, training=False
    )
    variant_hidden, _ = variant.cell(
        variant_previous_spin,
        [variant_states[0] + frontier[1], *variant_states[1:]],
        training=False,
    )
    assert not np.allclose(parent_hidden.numpy(), variant_hidden.numpy())


def test_exact_normalization_batch_independence_and_permutation():
    model = VerticalHiddenSnakeTKANNQS(
        lattice_size=2,
        units=8,
        seed=101,
    )
    all_states = tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(16, dtype=tf.int32)[:, None]
            // (2 ** tf.range(4, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )
    log_probabilities, log_amplitudes = model.log_probsamps(all_states)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(log_probabilities)).numpy(),
        1.0,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tf.math.real(log_amplitudes).numpy(),
        (0.5 * log_probabilities).numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    singleton = model.log_probsamps(all_states[:1])
    np.testing.assert_allclose(log_probabilities[:1].numpy(), singleton[0].numpy(), atol=1e-6)
    np.testing.assert_allclose(log_amplitudes[:1].numpy(), singleton[1].numpy(), atol=1e-6)
    permutation = tf.range(15, -1, -1)
    permuted = model.log_probsamps(tf.gather(all_states, permutation))
    inverse = tf.argsort(permutation)
    np.testing.assert_allclose(
        log_probabilities.numpy(), tf.gather(permuted[0], inverse).numpy(), atol=1e-6
    )
    np.testing.assert_allclose(
        log_amplitudes.numpy(), tf.gather(permuted[1], inverse).numpy(), atol=1e-6
    )


def test_full_batch_update_and_large_scoring_path_are_finite():
    model = VerticalHiddenSnakeTKANNQS(
        lattice_size=2,
        units=8,
        seed=101,
    )
    hamiltonian = HeisenbergHamiltonian(2)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model, hamiltonian, optimizer, samples_per_step=4
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    repeated = tf.zeros((20_000, 4), tf.float32)
    large_log_probabilities, large_log_amplitudes = model.log_probsamps(repeated)
    assert large_log_probabilities.shape == (20_000,)
    assert large_log_amplitudes.shape == (20_000,)
    assert np.all(np.isfinite(large_log_probabilities.numpy()))
    assert np.all(np.isfinite(large_log_amplitudes.numpy()))
