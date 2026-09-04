"""Focused contracts for fixed probability-logit scale 0.95."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from probability_logit_scale_model import (
    PROBABILITY_LOGIT_SCALE,
    SOFTMAX_TEMPERATURE,
    HalfForgetBiasInitNQS,
    ProbabilityLogitScale095NQS,
    build_model,
)
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    FROZEN_CALIBRATION,
    LATTICE_SIZE,
    LEARNING_RATE,
    PROBABILITY_LOGIT_SCALE as PROTOCOL_LOGIT_SCALE,
    SEED,
    SOFTMAX_TEMPERATURE as PROTOCOL_TEMPERATURE,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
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


def conditional_before_site(model, samples, target_index):
    samples = tf.cast(samples, tf.int32)
    snake_samples = tf.gather(samples, model.scan_indices, axis=1)
    batch_size = int(samples.shape[0])
    previous_spin = tf.zeros((batch_size, 2), tf.float32)
    states = model._zero_states(batch_size)
    hidden_frontier = [
        tf.zeros((batch_size, model.units), tf.float32)
        for _ in range(model.L)
    ]
    spin_frontier = [
        tf.zeros((batch_size, 2), tf.float32) for _ in range(model.L)
    ]
    first_spin_frontier = [
        tf.zeros((batch_size, 2), tf.float32) for _ in range(model.L)
    ]
    first_hidden_frontier = [
        tf.zeros((batch_size, model.units), tf.float32)
        for _ in range(model.L)
    ]

    for index in range(target_index + 1):
        x = int(model._physical_x(tf.constant(index)).numpy())
        row = index // model.L
        hidden, new_states = model.cell(
            model._horizontal_spin(tf.constant(index), previous_spin),
            [states[0] + hidden_frontier[x], *states[1:]],
            spin_frontier[x],
            model._vertical_boundary_value(
                tf.constant(row), first_spin_frontier[x]
            ),
            model._vertical_boundary_value(
                tf.constant(row), first_hidden_frontier[x]
            ),
            training=False,
        )
        hidden_frontier[x] = hidden
        if index == target_index:
            return model._site_logits(hidden), model._site_phases(hidden)
        spin = snake_samples[:, index]
        current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
        if row == 0:
            first_spin_frontier[x] = current_spin
            first_hidden_frontier[x] = hidden
        spin_frontier[x] = current_spin
        previous_spin = current_spin
        states = new_states
    raise AssertionError("target index was not reached")


def test_locked_protocol_sources_calibration_and_parameter_count():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert PROBABILITY_LOGIT_SCALE == 0.95
    assert PROTOCOL_LOGIT_SCALE == 0.95
    assert SOFTMAX_TEMPERATURE == 1.0 / 0.95
    assert PROTOCOL_TEMPERATURE == 1.0 / 0.95
    assert FROZEN_CALIBRATION["parent"][
        "mean_ratio_magnitude_opposite"
    ] == 0.777042031288147
    assert FROZEN_CALIBRATION["scaled"][
        "mean_ratio_magnitude_opposite"
    ] == 0.7928724884986877
    sources = verified_sources()
    assert len(sources) == 18
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_parent"] == 0
    assert protocol["parameter_difference_vs_moss"] == 131
    assert protocol["isolated_change"]["trainable_parameters_added"] == 0
    assert protocol["isolated_change"]["fixed_scale"] is True
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spin_parity"] is False
    assert protocol["global_spin_flip_z2"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_variables_logits_log_odds_and_phase_are_exact():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = ProbabilityLogitScale095NQS(2, 8, 101)
    assert parent.parameter_count == variant.parameter_count
    assert len(parent.trainable_variables) == len(variant.trainable_variables)
    for parent_variable, variant_variable in zip(
        parent.trainable_variables, variant.trainable_variables
    ):
        assert parent_variable.shape == variant_variable.shape
        np.testing.assert_array_equal(
            parent_variable.numpy(), variant_variable.numpy()
        )

    hidden = tf.reshape(tf.linspace(-0.8, 0.7, 24), (3, 8))
    parent_logits = parent._site_logits(hidden)
    variant_logits = variant._site_logits(hidden)
    np.testing.assert_allclose(
        variant_logits.numpy(),
        (0.95 * parent_logits).numpy(),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        (variant_logits[:, 0] - variant_logits[:, 1]).numpy(),
        (0.95 * (parent_logits[:, 0] - parent_logits[:, 1])).numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        parent._site_phases(hidden).numpy(),
        variant._site_phases(hidden).numpy(),
    )

    states = all_binary_states(4)
    parent_logp, parent_logpsi = parent.log_probsamps(states)
    variant_logp, variant_logpsi = variant.log_probsamps(states)
    assert not np.allclose(parent_logp.numpy(), variant_logp.numpy())
    np.testing.assert_array_equal(
        tf.math.imag(parent_logpsi).numpy(),
        tf.math.imag(variant_logpsi).numpy(),
    )
    np.testing.assert_allclose(
        tf.math.real(variant_logpsi).numpy(),
        (0.5 * variant_logp).numpy(),
        atol=1e-6,
    )


def test_sampler_and_scorer_share_scaled_logits():
    reference = HalfForgetBiasInitNQS(2, 8, 101)
    variant = ProbabilityLogitScale095NQS(2, 8, 101)
    reference_logits = reference._site_logits
    reference._site_logits = lambda hidden: 0.95 * reference_logits(hidden)

    tf.random.set_seed(777)
    reference_samples = reference.sample(64)
    tf.random.set_seed(777)
    variant_samples = variant.sample(64)
    np.testing.assert_array_equal(
        reference_samples.numpy(), variant_samples.numpy()
    )
    states = all_binary_states(4)
    expected = reference.log_probsamps(states)
    actual = variant.log_probsamps(states)
    np.testing.assert_array_equal(expected[0].numpy(), actual[0].numpy())
    np.testing.assert_array_equal(expected[1].numpy(), actual[1].numpy())


def test_normalization_batch_permutation_and_future_causality():
    model = ProbabilityLogitScale095NQS(2, 8, 101)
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
    permutation = tf.range(15, -1, -1)
    inverse = tf.argsort(permutation)
    permuted = model.log_probsamps(tf.gather(states, permutation))
    np.testing.assert_allclose(
        logp.numpy(), tf.gather(permuted[0], inverse).numpy(), atol=1e-6
    )
    np.testing.assert_allclose(
        logpsi.numpy(), tf.gather(permuted[1], inverse).numpy(), atol=1e-6
    )
    snake_a = tf.constant([[0, 1, 0, 0]], tf.int32)
    snake_b = tf.constant([[0, 1, 1, 1]], tf.int32)
    physical_a = tf.gather(snake_a, model.inverse_scan_indices, axis=1)
    physical_b = tf.gather(snake_b, model.inverse_scan_indices, axis=1)
    conditional_a = conditional_before_site(model, physical_a, 2)
    conditional_b = conditional_before_site(model, physical_b, 2)
    np.testing.assert_array_equal(
        conditional_a[0].numpy(), conditional_b[0].numpy()
    )
    np.testing.assert_array_equal(
        conditional_a[1].numpy(), conditional_b[1].numpy()
    )


def test_full_batch_gradients_update_b20000_checkpoint_and_import(tmp_path):
    model = ProbabilityLogitScale095NQS(2, 8, 101)
    hamiltonian = HeisenbergHamiltonian(2)
    samples = model.sample(4)
    with tf.GradientTape() as tape:
        _, logpsi = model.log_probsamps(samples)
        local = tf.stop_gradient(hamiltonian(model, samples, logpsi))
        centered = local - tf.reduce_mean(local)
        loss = 2.0 * tf.math.real(
            tf.reduce_mean(tf.math.conj(logpsi) * centered)
        )
    gradients = tape.gradient(loss, model.trainable_variables)
    assert all(gradient is not None for gradient in gradients)
    assert all(np.all(np.isfinite(gradient.numpy())) for gradient in gradients)

    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model, hamiltonian, optimizer, samples_per_step=4
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))

    checkpoint_path = tf.train.Checkpoint(
        model=model, optimizer=optimizer
    ).save(str(tmp_path / "model"))
    restored = ProbabilityLogitScale095NQS(2, 8, 101)
    restored_optimizer = tf.keras.optimizers.Adam(5e-4)
    restored_optimizer.build(restored.trainable_variables)
    status = tf.train.Checkpoint(
        model=restored, optimizer=restored_optimizer
    ).restore(checkpoint_path)
    status.assert_consumed()
    reference = model.log_probsamps(all_binary_states(4))
    actual = restored.log_probsamps(all_binary_states(4))
    np.testing.assert_array_equal(reference[0].numpy(), actual[0].numpy())
    np.testing.assert_array_equal(reference[1].numpy(), actual[1].numpy())

    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["TF_CPP_MIN_LOG_LEVEL"] = "3"
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(PROJECT)!r}); "
        "import probability_logit_scale_model; import run_experiment; "
        "m=probability_logit_scale_model.build_model(2,8,101); "
        "print(m.parameter_count, probability_logit_scale_model.PROBABILITY_LOGIT_SCALE)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.stdout.strip().endswith("0.95")

    runtime = "\n".join(
        (PROJECT / name).read_text()
        for name in (
            "probability_logit_scale_model.py",
            "protocol.py",
            "run_experiment.py",
        )
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime
