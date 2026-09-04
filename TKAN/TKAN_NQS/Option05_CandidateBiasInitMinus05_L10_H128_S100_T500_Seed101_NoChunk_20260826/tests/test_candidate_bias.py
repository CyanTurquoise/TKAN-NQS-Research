"""Contracts for candidate-bias initialization at -0.5."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from candidate_bias_model import (
    CANDIDATE_BIAS_INITIAL_VALUE,
    CandidateBiasInitMinus05NQS,
    HalfForgetBiasInitNQS,
    build_model,
)
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    FORGET_BIAS_INITIAL_VALUE,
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


PROJECT = Path(__file__).resolve().parents[1]


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def test_locked_protocol_sources_and_capacity():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert CANDIDATE_BIAS_INITIAL_VALUE == -0.5
    assert FORGET_BIAS_INITIAL_VALUE == 0.5
    sources = verified_sources()
    assert len(sources) == 15
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["isolated_change"]["trainable_parameters_added"] == 0
    assert protocol["isolated_change"]["equations_changed"] is False
    assert protocol["isolated_change"]["variant_initial_value"] == -0.5
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_only_candidate_bias_block_differs_from_parent():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = CandidateBiasInitMinus05NQS(2, 8, 101)
    assert parent.parameter_count == variant.parameter_count
    for parent_variable, variant_variable in zip(
        parent.trainable_variables,
        variant.trainable_variables,
    ):
        assert parent_variable.path == variant_variable.path
        assert parent_variable.shape == variant_variable.shape
        if variant_variable.path == variant.cell.bias.path:
            np.testing.assert_array_equal(
                variant_variable[:16].numpy(),
                parent_variable[:16].numpy(),
            )
            np.testing.assert_array_equal(
                parent_variable[16:].numpy(),
                np.zeros((8,), np.float32),
            )
            np.testing.assert_array_equal(
                variant_variable[16:].numpy(),
                np.full((8,), -0.5, np.float32),
            )
        else:
            np.testing.assert_array_equal(
                variant_variable.numpy(),
                parent_variable.numpy(),
            )

    bias = variant.cell.bias.numpy()
    np.testing.assert_array_equal(bias[:8], np.zeros((8,), np.float32))
    np.testing.assert_array_equal(bias[8:16], np.full((8,), 0.5, np.float32))
    np.testing.assert_array_equal(bias[16:], np.full((8,), -0.5, np.float32))
    assert float(variant.cell.candidate_kan_scale.numpy()) == 0.0
    assert float(variant.cell.kan_cell_write_scale.numpy()) == 0.0


def test_zero_context_first_cell_matches_sigmoid_bias_math():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = CandidateBiasInitMinus05NQS(2, 8, 101)
    inputs = tf.zeros((1, 2), tf.float32)
    states = variant._zero_states(1)
    zero_spin = tf.zeros((1, 2), tf.float32)
    zero_hidden = tf.zeros((1, 8), tf.float32)
    parent_values = parent.cell(
        inputs,
        states,
        zero_spin,
        zero_spin,
        zero_hidden,
        training=False,
    )
    variant_values = variant.cell(
        inputs,
        states,
        zero_spin,
        zero_spin,
        zero_hidden,
        training=False,
    )
    parent_expected = np.float32(0.25)
    candidate = tf.sigmoid(tf.constant(-0.5, tf.float32))
    variant_expected = np.float32(0.5 * candidate.numpy())
    np.testing.assert_allclose(
        parent_values[1][1].numpy(),
        parent_expected,
        rtol=0.0,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        variant_values[1][1].numpy(),
        variant_expected,
        rtol=0.0,
        atol=1e-7,
    )
    derivative = float((candidate * (1.0 - candidate)).numpy())
    assert derivative > 0.23
    assert np.all(variant_values[1][1].numpy() > 0.0)
    assert np.all(variant_values[0].numpy() > 0.0)


def test_exact_normalization_batch_independence_and_permutation():
    model = CandidateBiasInitMinus05NQS(2, 8, 101)
    states = all_binary_states(4)
    log_probabilities, log_amplitudes = model.log_probsamps(states)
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
    singleton = model.log_probsamps(states[:1])
    np.testing.assert_allclose(
        log_probabilities[:1].numpy(),
        singleton[0].numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        log_amplitudes[:1].numpy(),
        singleton[1].numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    permutation = tf.range(15, -1, -1)
    permuted = model.log_probsamps(tf.gather(states, permutation))
    inverse = tf.argsort(permutation)
    np.testing.assert_allclose(
        log_probabilities.numpy(),
        tf.gather(permuted[0], inverse).numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        log_amplitudes.numpy(),
        tf.gather(permuted[1], inverse).numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    sampled = model.sample(32)
    sampled_values = model.log_probsamps(sampled)
    assert sampled.shape == (32, 4)
    assert np.all(np.isfinite(sampled_values[0].numpy()))
    assert np.all(np.isfinite(sampled_values[1].numpy()))


def test_full_batch_update_changes_candidate_bias_and_large_scoring_is_finite():
    model = CandidateBiasInitMinus05NQS(2, 8, 101)
    candidate_before = model.cell.bias[16:].numpy().copy()
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert not np.array_equal(candidate_before, model.cell.bias[16:].numpy())
    assert np.all(np.isfinite(model.cell.bias.numpy()))
    assert np.isfinite(model.cell.candidate_kan_scale.numpy())
    assert np.isfinite(model.cell.kan_cell_write_scale.numpy())

    repeated = tf.zeros((20_000, 4), tf.float32)
    log_probabilities, log_amplitudes = model.log_probsamps(repeated)
    assert log_probabilities.shape == (20_000,)
    assert log_amplitudes.shape == (20_000,)
    assert np.all(np.isfinite(log_probabilities.numpy()))
    assert np.all(np.isfinite(log_amplitudes.numpy()))


def test_runner_imports_in_a_clean_subprocess():
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import run_experiment; "
                "print(run_experiment.EXPECTED_PARAMETER_COUNT)"
            ),
        ],
        cwd=PROJECT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().endswith(str(EXPECTED_PARAMETER_COUNT))
