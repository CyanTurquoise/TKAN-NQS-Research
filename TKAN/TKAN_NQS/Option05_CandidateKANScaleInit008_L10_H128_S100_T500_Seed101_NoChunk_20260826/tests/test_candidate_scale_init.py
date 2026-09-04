"""Contracts for candidate_kan_scale initialization at 0.08."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from candidate_scale_init_model import (
    CANDIDATE_KAN_SCALE_INITIAL_VALUE,
    CandidateKANScaleInit008NQS,
    HalfForgetBiasInitNQS,
    build_model,
)
from protocol import (
    CELL_WRITE_SCALE_INITIAL_VALUE,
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


def make_parent(lattice_size=2, units=8, seed=101):
    return HalfForgetBiasInitNQS(
        lattice_size=lattice_size,
        units=units,
        seed=seed,
    )


def test_locked_protocol_sources_and_capacity():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert CANDIDATE_KAN_SCALE_INITIAL_VALUE == 0.08
    assert CELL_WRITE_SCALE_INITIAL_VALUE == 0.0
    sources = verified_sources()
    assert len(sources) == 18
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["isolated_change"]["trainable_parameters_added"] == 0
    assert protocol["isolated_change"]["variant_initial_value"] == 0.08
    assert protocol["isolated_change"][
        "kan_cell_write_scale_initial_value"
    ] == 0.0
    assert protocol["advance_gate"]["beat_forget_bias_parent"] == (
        -0.649488410949707
    )
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_only_candidate_scalar_differs_and_beta_remains_zero():
    parent = make_parent()
    variant = CandidateKANScaleInit008NQS(
        lattice_size=2,
        units=8,
        seed=101,
    )
    assert parent.parameter_count == variant.parameter_count
    changed_path = variant.cell.candidate_kan_scale.path
    observed_changed = []
    for parent_variable, variant_variable in zip(
        parent.trainable_variables,
        variant.trainable_variables,
    ):
        assert parent_variable.path == variant_variable.path
        assert parent_variable.shape == variant_variable.shape
        if variant_variable.path == changed_path:
            assert float(parent_variable.numpy()) == 0.0
            np.testing.assert_array_equal(
                variant_variable.numpy(),
                np.asarray(0.08, dtype=np.float32),
            )
            observed_changed.append(variant_variable.path)
        else:
            np.testing.assert_array_equal(
                parent_variable.numpy(),
                variant_variable.numpy(),
            )
    assert observed_changed == [changed_path]
    assert float(variant.cell.kan_cell_write_scale.numpy()) == 0.0
    np.testing.assert_array_equal(
        variant.cell.bias[8:16].numpy(),
        np.full((8,), 0.5, np.float32),
    )
    np.testing.assert_array_equal(
        variant.cell.bias.numpy(),
        parent.cell.bias.numpy(),
    )
    np.testing.assert_array_equal(
        variant.probability_head.kernel.numpy(),
        parent.probability_head.kernel.numpy(),
    )
    np.testing.assert_array_equal(
        variant.phase_head.kernel.numpy(),
        parent.phase_head.kernel.numpy(),
    )


def test_reproducible_warm_start_and_seed_independent_scalar():
    first = CandidateKANScaleInit008NQS(2, 8, 101)
    second = CandidateKANScaleInit008NQS(2, 8, 101)
    different_seed = CandidateKANScaleInit008NQS(2, 8, 102)
    expected = np.asarray(0.08, dtype=np.float32)
    np.testing.assert_array_equal(first.cell.candidate_kan_scale.numpy(), expected)
    np.testing.assert_array_equal(second.cell.candidate_kan_scale.numpy(), expected)
    np.testing.assert_array_equal(
        different_seed.cell.candidate_kan_scale.numpy(),
        expected,
    )
    assert float(first.cell.kan_cell_write_scale.numpy()) == 0.0
    assert float(second.cell.kan_cell_write_scale.numpy()) == 0.0
    assert not np.array_equal(
        first.cell.kernel.numpy(),
        different_seed.cell.kernel.numpy(),
    )


def test_candidate_path_changes_only_when_kan_logit_is_nonzero():
    parent = make_parent()
    variant = CandidateKANScaleInit008NQS(2, 8, 101)
    inputs = tf.constant([[0.0, 1.0]], tf.float32)
    states = [
        tf.ones((1, 8), tf.float32),
        tf.ones((1, 8), tf.float32),
        *[tf.ones((1, 8), tf.float32) for _ in range(5)],
    ]

    parent.cell.aggregated_weight.assign(
        tf.zeros_like(parent.cell.aggregated_weight)
    )
    variant.cell.aggregated_weight.assign(
        tf.zeros_like(variant.cell.aggregated_weight)
    )
    parent.cell.aggregated_bias.assign(tf.zeros_like(parent.cell.aggregated_bias))
    variant.cell.aggregated_bias.assign(
        tf.zeros_like(variant.cell.aggregated_bias)
    )
    zero_spin = tf.zeros((1, 2), tf.float32)
    zero_hidden = tf.zeros((1, 8), tf.float32)
    parent_zero = parent.cell(
        inputs,
        states,
        zero_spin,
        zero_spin,
        zero_hidden,
        training=False,
    )
    variant_zero = variant.cell(
        inputs,
        states,
        zero_spin,
        zero_spin,
        zero_hidden,
        training=False,
    )
    np.testing.assert_allclose(
        parent_zero[0].numpy(),
        variant_zero[0].numpy(),
        rtol=0.0,
        atol=0.0,
    )
    for parent_state, variant_state in zip(parent_zero[1], variant_zero[1]):
        np.testing.assert_allclose(
            parent_state.numpy(),
            variant_state.numpy(),
            rtol=0.0,
            atol=0.0,
        )

    parent.cell.aggregated_bias.assign(tf.ones_like(parent.cell.aggregated_bias))
    variant.cell.aggregated_bias.assign(
        tf.ones_like(variant.cell.aggregated_bias)
    )
    parent_nonzero = parent.cell(
        inputs,
        states,
        zero_spin,
        zero_spin,
        zero_hidden,
        training=False,
    )
    variant_nonzero = variant.cell(
        inputs,
        states,
        zero_spin,
        zero_spin,
        zero_hidden,
        training=False,
    )
    assert not np.allclose(
        parent_nonzero[0].numpy(),
        variant_nonzero[0].numpy(),
    )
    assert not np.allclose(
        parent_nonzero[1][1].numpy(),
        variant_nonzero[1][1].numpy(),
    )
    for parent_state, variant_state in zip(
        parent_nonzero[1][2:],
        variant_nonzero[1][2:],
    ):
        np.testing.assert_allclose(
            parent_state.numpy(),
            variant_state.numpy(),
            rtol=0.0,
            atol=0.0,
        )


def test_exact_normalization_batch_independence_and_permutation():
    model = CandidateKANScaleInit008NQS(2, 8, 101)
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


def test_full_batch_update_changes_alpha_and_large_scoring_is_finite():
    model = CandidateKANScaleInit008NQS(2, 8, 101)
    alpha_before = model.cell.candidate_kan_scale.numpy().copy()
    np.testing.assert_array_equal(
        alpha_before,
        np.asarray(0.08, dtype=np.float32),
    )
    assert float(model.cell.kan_cell_write_scale.numpy()) == 0.0
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert not np.array_equal(
        model.cell.candidate_kan_scale.numpy(),
        alpha_before,
    )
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
