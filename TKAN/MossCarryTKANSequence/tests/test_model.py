import itertools
from pathlib import Path

import numpy as np
import tensorflow as tf

from TKAN.MossCarryTKANSequence import (
    ARMS,
    EXACT_MOSS,
    FULL_HYBRID,
    KAN_OUTPUT_ONLY,
    TKAN_MEMORY_ONLY,
    PeriodicMossCarryTKANNQS,
    assign_moss_initialization,
    initialization_record,
)


ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = (
    ROOT
    / "TKAN/SineGRU/experiments/MossInitFactorial_L10_H64_A4_D8_G8_S100_T500_Seed101_20260902/initializations/moss_h64_seed101_compatible_paths.npz"
)


def build(arm, lattice_size=2):
    model = PeriodicMossCarryTKANNQS(
        lattice_size,
        arm=arm,
        use_complex=True,
        h_symmetries=False,
        seed=101,
    )
    assign_moss_initialization(model, SNAPSHOT)
    return model


def manual_moss_cell(model, spin_inputs, hidden_states):
    spin_context = tf.concat(spin_inputs, axis=1)
    hidden_context = tf.concat(hidden_states, axis=1)
    full_context = tf.concat((spin_context, hidden_context), axis=1)
    candidate = tf.tanh(
        full_context @ model.cell.moss_candidate_kernel
        + model.cell.moss_candidate_bias
    )
    update = tf.sigmoid(
        full_context @ model.cell.moss_update_kernel
        + model.cell.moss_update_bias
    )
    carried = hidden_context @ model.cell.merge_kernel
    return update * candidate + (1.0 - update) * carried


def test_shapes_counts_and_masks():
    expected_masks = {
        EXACT_MOSS: (0.0, 0.0),
        TKAN_MEMORY_ONLY: (1.0, 0.0),
        KAN_OUTPUT_ONLY: (0.0, 1.0),
        FULL_HYBRID: (1.0, 1.0),
    }
    for arm in ARMS:
        model = build(arm)
        assert model.parameter_count == 105_950
        assert model.nontrainable_parameter_count == 160
        assert tuple(model.cell.merge_kernel.shape) == (256, 64)
        assert tuple(model.cell.tkan_input_kernel.shape) == (8, 192)
        assert tuple(model.cell.tkan_hidden_kernel.shape) == (256, 192)
        assert tuple(model.cell.output_kan_weight.shape) == (40, 64)
        assert (
            float(model.cell.memory_mask.numpy()),
            float(model.cell.output_kan_mask.numpy()),
        ) == expected_masks[arm]


def test_all_arms_have_identical_initial_wavefunction_and_parameters():
    models = [build(arm) for arm in ARMS]
    configurations = tf.constant(list(itertools.product((0.0, 1.0), repeat=4)))
    reference = models[0].log_probsamps(
        configurations, symmetrize=False, parity=False
    )
    reference_hashes = initialization_record(models[0])["tensor_sha256"]
    for model in models[1:]:
        actual = model.log_probsamps(
            configurations, symmetrize=False, parity=False
        )
        np.testing.assert_array_equal(actual[0].numpy(), reference[0].numpy())
        np.testing.assert_array_equal(actual[1].numpy(), reference[1].numpy())
        assert initialization_record(model)["tensor_sha256"] == reference_hashes


def test_exact_anchor_cell_matches_manual_moss_formula():
    model = build(EXACT_MOSS)
    spin_inputs = tuple(
        tf.reshape(tf.linspace(0.0 + index, 1.0 + index, 6), (3, 2))
        for index in range(4)
    )
    hidden_states = tuple(
        tf.reshape(tf.linspace(0.01 * index, 1.0 + 0.01 * index, 192), (3, 64))
        for index in range(4)
    )
    cell_state = tf.reshape(tf.linspace(-0.5, 0.5, 192), (3, 64))
    branch_states = [
        tf.reshape(tf.linspace(0.1 * index, 1.0 + 0.1 * index, 24), (3, 8))
        for index in range(5)
    ]
    hidden, _, _ = model.cell(
        spin_inputs, hidden_states, cell_state, branch_states, training=False
    )
    expected = manual_moss_cell(model, spin_inputs, hidden_states)
    np.testing.assert_allclose(hidden.numpy(), expected.numpy(), rtol=0.0, atol=1e-7)


def test_exact_l2_normalization_batch_independence_and_causality():
    model = build(FULL_HYBRID)
    configurations = tf.constant(list(itertools.product((0.0, 1.0), repeat=4)))
    logp, _ = model.log_probsamps(configurations, symmetrize=False, parity=False)
    np.testing.assert_allclose(np.sum(np.exp(logp.numpy())), 1.0, rtol=0.0, atol=1e-6)

    target = configurations[5:6]
    alone = model(target, training=False).numpy()[0]
    together = model(tf.concat((configurations[:2], target), axis=0), training=False).numpy()[2]
    np.testing.assert_allclose(alone, together, rtol=0.0, atol=1e-6)

    first = configurations[3:4]
    second = tf.identity(first).numpy()
    scan_order = (0, 2, 3, 1)
    second[0, scan_order[-1]] = 1.0 - second[0, scan_order[-1]]
    logits_first = model(first, training=False).numpy()
    logits_second = model(tf.constant(second), training=False).numpy()
    np.testing.assert_allclose(
        logits_first[:, scan_order[:-1]],
        logits_second[:, scan_order[:-1]],
        rtol=0.0,
        atol=1e-6,
    )


def test_zero_start_gradient_structure():
    configurations = tf.constant(list(itertools.product((0.0, 1.0), repeat=4)))
    for arm in ARMS:
        model = build(arm)
        with tf.GradientTape() as tape:
            logp, logpsi = model.log_probsamps(
                configurations, symmetrize=False, parity=False
            )
            objective = tf.reduce_sum(logp) + tf.reduce_sum(tf.math.imag(logpsi))
        gradients = tape.gradient(objective, model.trainable_variables)
        gradient_map = {
            variable.name: gradient for variable, gradient in zip(model.trainable_variables, gradients)
        }
        assert all(gradient is not None for gradient in gradients)
        memory_gradient = gradient_map[model.cell.memory_gain.name]
        output_gradient = gradient_map[model.cell.output_kan_gain.name]
        assert np.isfinite(memory_gradient.numpy())
        assert np.isfinite(output_gradient.numpy())
        if arm in (EXACT_MOSS, KAN_OUTPUT_ONLY):
            assert float(memory_gradient.numpy()) == 0.0
        if arm in (EXACT_MOSS, TKAN_MEMORY_ONLY):
            assert float(output_gradient.numpy()) == 0.0


def test_anchor_shared_gradients_and_one_adam_update_match_manual_moss():
    model = build(EXACT_MOSS)
    reference = build(EXACT_MOSS)
    spin_inputs = tuple(
        tf.reshape(tf.linspace(float(index), float(index) + 1.0, 6), (3, 2))
        for index in range(4)
    )
    hidden_states = tuple(
        tf.reshape(tf.linspace(0.02 * index, 1.0 + 0.02 * index, 192), (3, 64))
        for index in range(4)
    )
    cell_state, branch_states = model.cell.initial_states(3)
    reference_cell, reference_branches = reference.cell.initial_states(3)
    model_variables = [
        model.cell.moss_candidate_kernel,
        model.cell.moss_candidate_bias,
        model.cell.moss_update_kernel,
        model.cell.moss_update_bias,
        model.cell.merge_kernel,
    ]
    reference_variables = [
        reference.cell.moss_candidate_kernel,
        reference.cell.moss_candidate_bias,
        reference.cell.moss_update_kernel,
        reference.cell.moss_update_bias,
        reference.cell.merge_kernel,
    ]
    with tf.GradientTape() as tape:
        hidden, _, _ = model.cell(
            spin_inputs,
            hidden_states,
            cell_state,
            branch_states,
            training=False,
        )
        objective = tf.reduce_sum(hidden**2)
    gradients = tape.gradient(objective, model_variables)
    with tf.GradientTape() as tape:
        manual = manual_moss_cell(reference, spin_inputs, hidden_states)
        reference_objective = tf.reduce_sum(manual**2)
    reference_gradients = tape.gradient(reference_objective, reference_variables)
    for actual, expected in zip(gradients, reference_gradients):
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=0.0, atol=1e-6)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    reference_optimizer = tf.keras.optimizers.Adam(5e-4)
    optimizer.apply_gradients(zip(gradients, model_variables))
    reference_optimizer.apply_gradients(zip(reference_gradients, reference_variables))
    for actual, expected in zip(model_variables, reference_variables):
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=0.0, atol=1e-7)
