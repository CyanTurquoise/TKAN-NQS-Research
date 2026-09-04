"""Contracts for the sigma=0.08 packed-main-gate initialization arm."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from main_gate_gaussian_model import (
    INPUT_KERNEL_SEED_OFFSET,
    MAIN_GATE_GAUSSIAN_STD,
    RECURRENT_KERNEL_SEED_OFFSET,
    MainGateGaussianInitNQS,
    ScaledProbabilityHeadInitNQS,
    build_model,
)
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    INPUT_KERNEL_STATELESS_SEED,
    LATTICE_SIZE,
    LEARNING_RATE,
    RECURRENT_KERNEL_STATELESS_SEED,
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
    assert MAIN_GATE_GAUSSIAN_STD == 0.08
    assert INPUT_KERNEL_STATELESS_SEED == (101, INPUT_KERNEL_SEED_OFFSET)
    assert RECURRENT_KERNEL_STATELESS_SEED == (
        101,
        RECURRENT_KERNEL_SEED_OFFSET,
    )
    sources = verified_sources()
    assert len(sources) == 13
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["isolated_change"]["trainable_parameters_added"] == 0
    assert protocol["isolated_change"]["changed_variables"] == [
        "cell.kernel",
        "cell.recurrent_kernel",
    ]
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_only_two_tensors_differ_and_gate_bias_is_preserved():
    parent = ScaledProbabilityHeadInitNQS(
        lattice_size=2,
        units=8,
        seed=101,
        kernel_scale=0.12,
    )
    variant = MainGateGaussianInitNQS(lattice_size=2, units=8, seed=101)

    assert parent.parameter_count == variant.parameter_count
    changed = {
        variant.cell.kernel.path,
        variant.cell.recurrent_kernel.path,
    }
    observed_changed = set()
    for parent_variable, variant_variable in zip(
        parent.trainable_variables,
        variant.trainable_variables,
    ):
        assert parent_variable.path == variant_variable.path
        assert parent_variable.shape == variant_variable.shape
        if variant_variable.path in changed:
            assert not np.array_equal(
                parent_variable.numpy(),
                variant_variable.numpy(),
            )
            observed_changed.add(variant_variable.path)
        else:
            np.testing.assert_array_equal(
                parent_variable.numpy(),
                variant_variable.numpy(),
            )
    assert observed_changed == changed

    bias = variant.cell.bias.numpy()
    np.testing.assert_array_equal(bias[:8], np.zeros(8, np.float32))
    np.testing.assert_array_equal(bias[8:16], np.ones(8, np.float32))
    np.testing.assert_array_equal(bias[16:], np.zeros(8, np.float32))
    np.testing.assert_array_equal(
        variant.probability_head.kernel.numpy(),
        parent.probability_head.kernel.numpy(),
    )
    np.testing.assert_array_equal(
        variant.phase_head.kernel.numpy(),
        parent.phase_head.kernel.numpy(),
    )


def test_stateless_gaussian_draws_are_exact_and_reproducible():
    first = MainGateGaussianInitNQS(lattice_size=2, units=8, seed=101)
    second = MainGateGaussianInitNQS(lattice_size=2, units=8, seed=101)
    different_seed = MainGateGaussianInitNQS(lattice_size=2, units=8, seed=102)

    expected_input = tf.random.stateless_normal(
        first.cell.kernel.shape,
        seed=(101, INPUT_KERNEL_SEED_OFFSET),
        stddev=MAIN_GATE_GAUSSIAN_STD,
        dtype=tf.float32,
    )
    expected_recurrent = tf.random.stateless_normal(
        first.cell.recurrent_kernel.shape,
        seed=(101, RECURRENT_KERNEL_SEED_OFFSET),
        stddev=MAIN_GATE_GAUSSIAN_STD,
        dtype=tf.float32,
    )
    np.testing.assert_array_equal(first.cell.kernel.numpy(), expected_input.numpy())
    np.testing.assert_array_equal(
        first.cell.recurrent_kernel.numpy(),
        expected_recurrent.numpy(),
    )
    np.testing.assert_array_equal(
        first.cell.kernel.numpy(),
        second.cell.kernel.numpy(),
    )
    np.testing.assert_array_equal(
        first.cell.recurrent_kernel.numpy(),
        second.cell.recurrent_kernel.numpy(),
    )
    assert not np.array_equal(
        first.cell.kernel.numpy(),
        different_seed.cell.kernel.numpy(),
    )
    assert not np.array_equal(
        first.cell.recurrent_kernel.numpy(),
        different_seed.cell.recurrent_kernel.numpy(),
    )

    production = build_model()
    assert abs(float(tf.reduce_mean(production.cell.kernel).numpy())) < 0.01
    assert abs(float(tf.reduce_mean(production.cell.recurrent_kernel).numpy())) < 0.01
    assert abs(
        float(tf.math.reduce_std(production.cell.kernel).numpy())
        - MAIN_GATE_GAUSSIAN_STD
    ) < 0.005
    assert abs(
        float(tf.math.reduce_std(production.cell.recurrent_kernel).numpy())
        - MAIN_GATE_GAUSSIAN_STD
    ) < 0.005


def test_exact_normalization_batch_independence_and_permutation():
    model = MainGateGaussianInitNQS(lattice_size=2, units=8, seed=101)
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


def test_full_batch_update_changes_both_kernels_and_large_scoring_is_finite():
    model = MainGateGaussianInitNQS(lattice_size=2, units=8, seed=101)
    input_before = model.cell.kernel.numpy().copy()
    recurrent_before = model.cell.recurrent_kernel.numpy().copy()
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert not np.array_equal(input_before, model.cell.kernel.numpy())
    assert not np.array_equal(
        recurrent_before,
        model.cell.recurrent_kernel.numpy(),
    )
    assert np.all(np.isfinite(model.cell.kernel.numpy()))
    assert np.all(np.isfinite(model.cell.recurrent_kernel.numpy()))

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
