"""Focused contracts for probability-readout hidden centering."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from probability_hidden_centering_model import (
    HalfForgetBiasInitNQS,
    ProbabilityHiddenCenteringNQS,
    build_model,
)
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    FORGET_BIAS_INITIAL_VALUE,
    LATTICE_SIZE,
    LEARNING_RATE,
    PARENT_LAST_10_ENERGY_PER_SITE,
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


def test_locked_protocol_sources_count_and_parent_gate():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert FORGET_BIAS_INITIAL_VALUE == 0.5
    assert PARENT_LAST_10_ENERGY_PER_SITE == -0.649488410949707
    sources = verified_sources()
    assert len(sources) == 25
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_parent"] == 1
    assert protocol["parameter_difference_vs_moss"] == 132
    assert protocol["isolated_change"]["trainable_parameters_added"] == 1
    assert protocol["isolated_change"]["zero_delta_initialization"] is True
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spin_parity"] is False
    assert protocol["global_spin_flip_z2"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_parent_variables_initial_wavefunction_and_samples_are_exact():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = ProbabilityHiddenCenteringNQS(2, 8, 101)
    gamma = variant.probability_hidden_centering_scale
    np.testing.assert_array_equal(gamma.numpy(), np.float32(0.0))
    variant_common = [
        variable
        for variable in variant.trainable_variables
        if variable is not gamma
    ]
    assert variant.parameter_count == parent.parameter_count + 1
    assert len(parent.trainable_variables) == len(variant_common)
    for parent_variable, variant_variable in zip(
        parent.trainable_variables, variant_common
    ):
        assert parent_variable.shape == variant_variable.shape
        np.testing.assert_allclose(
            parent_variable.numpy(),
            variant_variable.numpy(),
            rtol=0.0,
            atol=0.0,
        )
    np.testing.assert_allclose(
        variant.cell.bias.numpy()[8:16],
        np.full((8,), 0.5, np.float32),
        rtol=0.0,
        atol=0.0,
    )

    states = all_binary_states(4)
    parent_logp, parent_logpsi = parent.log_probsamps(states)
    variant_logp, variant_logpsi = variant.log_probsamps(states)
    np.testing.assert_allclose(
        parent_logp.numpy(), variant_logp.numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        parent_logpsi.numpy(),
        variant_logpsi.numpy(),
        rtol=0.0,
        atol=0.0,
    )
    tf.random.set_seed(777)
    parent_samples = parent.sample(32)
    tf.random.set_seed(777)
    variant_samples = variant.sample(32)
    np.testing.assert_array_equal(
        parent_samples.numpy(), variant_samples.numpy()
    )


def test_centering_equation_is_amplitude_only_and_gamma_gradient_is_exact():
    model = ProbabilityHiddenCenteringNQS(2, 8, 101)
    hidden = tf.constant(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        ],
        tf.float32,
    )
    kernel = tf.reshape(tf.range(1, 17, dtype=tf.float32), (8, 2)) / 100.0
    model.probability_head.kernel.assign(kernel)
    model.probability_head.bias.assign(tf.constant([0.1, -0.2], tf.float32))
    raw_phase = model._site_phases(hidden)
    raw_logits = model.probability_head(hidden)

    model.probability_hidden_centering_scale.assign(1.0)
    centered_hidden = model._probability_hidden(hidden)
    centered_logits = model._site_logits(hidden)
    expected_hidden = hidden - tf.reduce_mean(hidden, axis=1, keepdims=True)
    expected_logits = model.probability_head(expected_hidden)
    np.testing.assert_allclose(
        centered_hidden.numpy(), expected_hidden.numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        tf.reduce_mean(centered_hidden, axis=1).numpy(),
        np.zeros((2,), np.float32),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        centered_logits.numpy(), expected_logits.numpy(), rtol=0.0, atol=0.0
    )
    assert not np.allclose(raw_logits.numpy(), centered_logits.numpy())
    np.testing.assert_allclose(
        raw_phase.numpy(), model._site_phases(hidden).numpy(), rtol=0.0, atol=0.0
    )

    zero_mean_hidden = expected_hidden
    model.probability_hidden_centering_scale.assign(0.37)
    np.testing.assert_allclose(
        model._probability_hidden(zero_mean_hidden).numpy(),
        zero_mean_hidden.numpy(),
        atol=1e-6,
    )

    model.probability_hidden_centering_scale.assign(0.0)
    coefficients = tf.constant([[0.7, -0.3], [0.2, 0.9]], tf.float32)
    with tf.GradientTape() as tape:
        logits = model._site_logits(hidden)
        objective = tf.reduce_sum(coefficients * logits)
    actual_gradient = tape.gradient(
        objective, model.probability_hidden_centering_scale
    )
    hidden_mean = tf.reduce_mean(hidden, axis=1)
    column_sums = tf.reduce_sum(model.probability_head.kernel, axis=0)
    expected_gradient = -tf.reduce_sum(
        coefficients * hidden_mean[:, None] * column_sums[None, :]
    )
    np.testing.assert_allclose(
        actual_gradient.numpy(),
        expected_gradient.numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    assert np.isfinite(actual_gradient.numpy())
    assert actual_gradient.numpy() != 0.0


def test_exact_normalization_batch_independence_and_permutation():
    model = ProbabilityHiddenCenteringNQS(2, 8, 101)
    model.probability_hidden_centering_scale.assign(0.6)
    states = all_binary_states(4)
    logp, logpsi = model.log_probsamps(states)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(logp)).numpy(),
        1.0,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tf.math.real(logpsi).numpy(), (0.5 * logp).numpy(), atol=1e-6
    )
    singleton = model.log_probsamps(states[:1])
    np.testing.assert_allclose(
        logp[:1].numpy(), singleton[0].numpy(), atol=1e-6
    )
    np.testing.assert_allclose(
        logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6
    )
    permutation = tf.range(15, -1, -1)
    inverse = tf.argsort(permutation)
    permuted_logp, permuted_logpsi = model.log_probsamps(
        tf.gather(states, permutation)
    )
    np.testing.assert_allclose(
        logp.numpy(), tf.gather(permuted_logp, inverse).numpy(), atol=1e-6
    )
    np.testing.assert_allclose(
        logpsi.numpy(),
        tf.gather(permuted_logpsi, inverse).numpy(),
        atol=1e-6,
    )


def test_full_batch_updates_activate_gamma_and_b20000_is_finite():
    model = ProbabilityHiddenCenteringNQS(2, 8, 101)
    gamma = model.probability_hidden_centering_scale
    optimizer = tf.keras.optimizers.Adam(5e-4)
    train_step = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )
    first = train_step()
    second = train_step()
    assert all(
        np.all(np.isfinite(value.numpy())) for value in (*first, *second)
    )
    assert gamma.numpy() != 0.0
    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))

    runtime = "\n".join(
        (PROJECT / name).read_text()
        for name in (
            "probability_hidden_centering_model.py",
            "protocol.py",
            "run_experiment.py",
        )
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime


def test_checkpoint_roundtrip_restores_model_optimizer_and_gamma(tmp_path):
    model = ProbabilityHiddenCenteringNQS(2, 8, 101)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    train_step = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )
    train_step()
    states = all_binary_states(4)
    expected_values = model.log_probsamps(states)
    expected_variables = [
        variable.numpy().copy() for variable in model.trainable_variables
    ]
    checkpoint_path = tf.train.Checkpoint(
        model=model, optimizer=optimizer
    ).save(str(tmp_path / "model"))

    restored_model = ProbabilityHiddenCenteringNQS(2, 8, 101)
    restored_optimizer = tf.keras.optimizers.Adam(5e-4)
    restored_optimizer.build(restored_model.trainable_variables)
    status = tf.train.Checkpoint(
        model=restored_model,
        optimizer=restored_optimizer,
    ).restore(checkpoint_path)
    status.assert_consumed()
    for expected, actual in zip(
        expected_variables, restored_model.trainable_variables
    ):
        np.testing.assert_allclose(
            expected, actual.numpy(), rtol=0.0, atol=0.0
        )
    restored_values = restored_model.log_probsamps(states)
    np.testing.assert_allclose(
        expected_values[0].numpy(), restored_values[0].numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        expected_values[1].numpy(), restored_values[1].numpy(), rtol=0.0, atol=0.0
    )
    assert optimizer.iterations.numpy() == restored_optimizer.iterations.numpy()


def test_clean_subprocess_import_and_help():
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = "-1"
    imported = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import probability_hidden_centering_model as m; "
                "import run_experiment; "
                "print('clean-import-ok', m.build_model(2,8,101).parameter_count)"
            ),
        ],
        cwd=PROJECT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert imported.returncode == 0, imported.stderr
    assert "clean-import-ok" in imported.stdout

    help_result = subprocess.run(
        [sys.executable, str(PROJECT / "run_experiment.py"), "--help"],
        cwd=PROJECT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0, help_result.stderr
    assert "--output" in help_result.stdout
    assert "--print-every" in help_result.stdout
