"""Contracts for the main vertical-boundary hidden path."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from boundary_hidden_model import (
    MainVerticalBoundaryHiddenNQS,
    ScaledProbabilityHeadInitNQS,
    build_model,
)
from protocol import EXPECTED_PARAMETER_COUNT, experiment_protocol
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources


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


def test_clean_subprocess_runner_import_and_help():
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = "-1"
    imported = subprocess.run(
        [
            sys.executable,
            "-c",
            "import run_experiment; print('runner-import-ok')",
        ],
        cwd=PROJECT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert imported.returncode == 0, imported.stderr
    assert "runner-import-ok" in imported.stdout

    help_result = subprocess.run(
        [sys.executable, str(PROJECT / "run_experiment.py"), "--help"],
        cwd=PROJECT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0, help_result.stderr
    assert "--arm" in help_result.stdout
    assert "main_vertical_boundary_hidden" in help_result.stdout


def test_protocol_capacity_parent_variables_and_initial_wavefunction():
    sources = verified_sources()
    assert len(sources) == 27
    protocol = experiment_protocol("main_vertical_boundary_hidden", sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_moss"] == 132
    assert protocol["isolated_change"]["trainable_parameters_added"] == 1
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    parent = ScaledProbabilityHeadInitNQS(2, 8, 101, kernel_scale=0.12)
    variant = MainVerticalBoundaryHiddenNQS(2, 8, 101)
    assert variant.parameter_count == parent.parameter_count + 1
    np.testing.assert_array_equal(
        variant.cell.main_vertical_boundary_hidden_scale.numpy(), 0.0
    )
    variant_common_variables = [
        *variant.cell.trainable_variables[:6],
        *variant.cell.trainable_variables[7:],
    ]
    for parent_variable, variant_variable in zip(
        parent.cell.trainable_variables,
        variant_common_variables,
    ):
        np.testing.assert_allclose(
            parent_variable.numpy(), variant_variable.numpy(), rtol=0.0, atol=0.0
        )
    np.testing.assert_allclose(
        parent.probability_head.kernel.numpy(),
        variant.probability_head.kernel.numpy(),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        parent.phase_head.kernel.numpy(),
        variant.phase_head.kernel.numpy(),
        rtol=0.0,
        atol=0.0,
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


def test_scalar_activates_only_when_boundary_hidden_is_nonzero():
    model = MainVerticalBoundaryHiddenNQS(2, 8, 101)
    inputs = tf.constant([[1.0, 0.0]], tf.float32)
    vertical_spin = tf.constant([[0.0, 1.0]], tf.float32)
    boundary_spin = tf.constant([[1.0, 0.0]], tf.float32)
    states = [
        tf.ones((1, 8), tf.float32),
        tf.ones((1, 8), tf.float32),
        *[tf.ones((1, 8), tf.float32) for _ in range(5)],
    ]
    zero_boundary = tf.zeros((1, 8), tf.float32)
    nonzero_boundary = tf.ones((1, 8), tf.float32)
    baseline = model.cell(
        inputs,
        states,
        vertical_spin,
        boundary_spin,
        zero_boundary,
        training=False,
    )
    model.cell.main_vertical_boundary_hidden_scale.assign(1.0)
    zero_value = model.cell(
        inputs,
        states,
        vertical_spin,
        boundary_spin,
        zero_boundary,
        training=False,
    )
    active_value = model.cell(
        inputs,
        states,
        vertical_spin,
        boundary_spin,
        nonzero_boundary,
        training=False,
    )
    np.testing.assert_allclose(
        baseline[0].numpy(), zero_value[0].numpy(), rtol=0.0, atol=0.0
    )
    assert not np.allclose(zero_value[0].numpy(), active_value[0].numpy())
    for zero_branch, active_branch in zip(
        zero_value[1][2:], active_value[1][2:]
    ):
        np.testing.assert_allclose(
            zero_branch.numpy(), active_branch.numpy(), rtol=0.0, atol=0.0
        )


def test_normalization_batch_independence_update_and_large_scoring():
    model = build_model(2, 8, 101)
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
    np.testing.assert_allclose(
        logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6
    )
    optimizer = tf.keras.optimizers.Adam(5e-4)
    train_step = make_train_step(
        model, HeisenbergHamiltonian(2), optimizer, samples_per_step=4
    )
    first = train_step()
    second = train_step()
    assert all(np.all(np.isfinite(value.numpy())) for value in (*first, *second))
    assert model.cell.main_vertical_boundary_hidden_scale.numpy() != 0.0
    large = model.log_probsamps(tf.zeros((20_000, 4), tf.float32))
    assert np.all(np.isfinite(large[0].numpy()))
    assert np.all(np.isfinite(large[1].numpy()))
