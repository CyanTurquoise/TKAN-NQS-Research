"""Focused contracts for the forget-bias 0.7 dose-completion arm."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from forget_bias_07_model import (
    FORGET_BIAS_INITIAL_VALUE,
    PROBABILITY_KERNEL_SCALE,
    ForgetBiasInit07NQS,
    ScaledProbabilityHeadInitNQS,
    build_model,
)
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    HALF_BIAS_LAST_10_ENERGY_PER_SITE,
    LAST_10_QUADRATIC_PREDICTION,
    LAST_10_QUADRATIC_VERTEX,
    LAST_20_QUADRATIC_VERTEX,
    LATTICE_SIZE,
    LEARNING_RATE,
    PROBABILITY_KERNEL_SCALE as PROTOCOL_PROBABILITY_KERNEL_SCALE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    VARIANT_FORGET_BIAS,
    experiment_protocol,
)
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources


PROJECT = Path(__file__).resolve().parents[1]


def parent_model(lattice_size=2, units=8, seed=101):
    return ScaledProbabilityHeadInitNQS(
        lattice_size=lattice_size,
        units=units,
        seed=seed,
        kernel_scale=PROBABILITY_KERNEL_SCALE,
    )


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


def test_locked_protocol_dose_results_and_parameter_count():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert PROBABILITY_KERNEL_SCALE == 0.12
    assert PROTOCOL_PROBABILITY_KERNEL_SCALE == 0.12
    assert FORGET_BIAS_INITIAL_VALUE == 0.7
    assert VARIANT_FORGET_BIAS == 0.7
    assert LAST_10_QUADRATIC_VERTEX == 0.6924006899268962
    assert LAST_10_QUADRATIC_PREDICTION == -0.6497536730962801
    assert LAST_20_QUADRATIC_VERTEX == 0.6400817383341941
    sources = verified_sources()
    assert len(sources) == 24
    result_paths = (
        "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_probability_head_init_fine_l10_h128_s100_t500_seed101_no_chunk_20260826/twelve_hundredths_probability_head/result.json",
        "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json",
        "TKAN/TKAN_NQS/Option05_ForgetBiasInitZero_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_zero_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json",
    )
    for path in result_paths:
        assert sources[path]["verification"] == "matched_predeclared_sha256"
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_parent"] == 0
    assert protocol["parameter_difference_vs_moss"] == 131
    assert protocol["isolated_change"]["trainable_parameters_added"] == 0
    assert protocol["isolated_change"]["equations_changed"] is False
    assert protocol["advance_gate"]["beat_half_bias_winner"] == (
        HALF_BIAS_LAST_10_ENERGY_PER_SITE
    )
    assert "descriptive only" in protocol["isolated_change"][
        "low_confidence_caveat"
    ]
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spin_parity"] is False
    assert protocol["global_spin_flip_z2"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_only_middle_bias_slice_differs_from_direct_parent():
    parent = parent_model()
    variant = ForgetBiasInit07NQS(2, 8, 101)
    assert parent.parameter_count == variant.parameter_count
    assert len(parent.trainable_variables) == len(variant.trainable_variables)
    for parent_variable, variant_variable in zip(
        parent.trainable_variables, variant.trainable_variables
    ):
        assert parent_variable.shape == variant_variable.shape
        if parent_variable is parent.cell.bias:
            np.testing.assert_array_equal(
                parent_variable[:8].numpy(), variant_variable[:8].numpy()
            )
            np.testing.assert_array_equal(
                parent_variable[16:].numpy(), variant_variable[16:].numpy()
            )
            np.testing.assert_array_equal(
                parent_variable[8:16].numpy(), np.ones((8,), np.float32)
            )
            np.testing.assert_array_equal(
                variant_variable[8:16].numpy(),
                np.full((8,), np.float32(0.7), np.float32),
            )
        else:
            np.testing.assert_array_equal(
                parent_variable.numpy(), variant_variable.numpy()
            )


def test_first_site_is_exact_and_nonzero_cell_matches_forget_equation():
    parent = parent_model()
    variant = ForgetBiasInit07NQS(2, 8, 101)
    zero_spin = tf.zeros((3, 2), tf.float32)
    zero_hidden = tf.zeros((3, 8), tf.float32)
    parent_hidden, parent_states = parent.cell(
        zero_spin,
        parent._zero_states(3),
        zero_spin,
        zero_spin,
        zero_hidden,
        training=False,
    )
    variant_hidden, variant_states = variant.cell(
        zero_spin,
        variant._zero_states(3),
        zero_spin,
        zero_spin,
        zero_hidden,
        training=False,
    )
    np.testing.assert_array_equal(parent_hidden.numpy(), variant_hidden.numpy())
    for parent_state, variant_state in zip(parent_states, variant_states):
        np.testing.assert_array_equal(
            parent_state.numpy(), variant_state.numpy()
        )
    np.testing.assert_array_equal(
        parent._site_logits(parent_hidden).numpy(),
        variant._site_logits(variant_hidden).numpy(),
    )
    np.testing.assert_array_equal(
        parent._site_phases(parent_hidden).numpy(),
        variant._site_phases(variant_hidden).numpy(),
    )

    inputs = tf.constant([[1.0, 0.0]], tf.float32)
    previous_hidden = tf.reshape(tf.linspace(-0.4, 0.3, 8), (1, 8))
    previous_cell = tf.reshape(tf.linspace(0.2, 0.9, 8), (1, 8))
    states = [
        previous_hidden,
        previous_cell,
        *[
            tf.reshape(tf.linspace(-0.2, 0.5, 8), (1, 8))
            for _ in range(5)
        ],
    ]
    vertical_spin = tf.constant([[0.0, 1.0]], tf.float32)
    boundary_spin = tf.constant([[1.0, 0.0]], tf.float32)
    boundary_hidden = tf.reshape(tf.linspace(0.1, 0.8, 8), (1, 8))
    parent_hidden, parent_states = parent.cell(
        inputs, states, vertical_spin, boundary_spin, boundary_hidden, training=False
    )
    variant_hidden, variant_states = variant.cell(
        inputs, states, vertical_spin, boundary_spin, boundary_hidden, training=False
    )
    parent_gates = (
        tf.matmul(inputs, parent.cell.kernel)
        + tf.matmul(previous_hidden, parent.cell.recurrent_kernel)
        + parent.cell.bias
    )
    variant_gates = (
        tf.matmul(inputs, variant.cell.kernel)
        + tf.matmul(previous_hidden, variant.cell.recurrent_kernel)
        + variant.cell.bias
    )
    parent_forget = tf.sigmoid(tf.split(parent_gates, 3, axis=1)[1])
    variant_forget = tf.sigmoid(tf.split(variant_gates, 3, axis=1)[1])
    expected_variant_cell = (
        parent_states[1] + (variant_forget - parent_forget) * previous_cell
    )
    np.testing.assert_allclose(
        variant_states[1].numpy(),
        expected_variant_cell.numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    for parent_state, variant_state in zip(
        parent_states[2:], variant_states[2:]
    ):
        np.testing.assert_array_equal(
            parent_state.numpy(), variant_state.numpy()
        )
    assert not np.allclose(parent_hidden.numpy(), variant_hidden.numpy())


def test_normalization_batch_permutation_and_future_causality():
    model = ForgetBiasInit07NQS(2, 8, 101)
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


def test_finite_update_b20000_checkpoint_and_clean_subprocess(tmp_path):
    model = ForgetBiasInit07NQS(2, 8, 101)
    initial_bias = model.cell.bias[8:16].numpy().copy()
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model, HeisenbergHamiltonian(2), optimizer, samples_per_step=4
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert np.any(model.cell.bias[8:16].numpy() != initial_bias)

    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))

    checkpoint_path = tf.train.Checkpoint(
        model=model, optimizer=optimizer
    ).save(str(tmp_path / "model"))
    restored = ForgetBiasInit07NQS(2, 8, 101)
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
        "import forget_bias_07_model; import run_experiment; "
        "m=forget_bias_07_model.build_model(2,8,101); "
        "print(m.parameter_count, float(m.cell.bias[8:16][0]))"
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
    assert completed.stdout.strip().endswith("0.699999988079071")

    runtime = "\n".join(
        (PROJECT / name).read_text()
        for name in (
            "forget_bias_07_model.py",
            "protocol.py",
            "run_experiment.py",
        )
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime
