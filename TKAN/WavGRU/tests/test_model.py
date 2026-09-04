import inspect
import itertools

import keras
import numpy as np
import tensorflow as tf

from WavGRU import (
    BRANCH_INPUT_DIM,
    BRANCH_OUTPUT_DIM,
    HIDDEN_UNITS,
    MORLET_OMEGA0,
    NUM_BRANCHES,
    NUM_WAVELETS,
    MorletWavKANLayer,
    PeriodicWavGRU,
    WavGRUCell,
)


def test_locked_architecture_and_parameter_count():
    model = PeriodicWavGRU(2, seed=101)
    model(tf.zeros((1, 4), tf.float32))
    assert HIDDEN_UNITS == 64
    assert BRANCH_INPUT_DIM == 4
    assert BRANCH_OUTPUT_DIM == 8
    assert NUM_WAVELETS == 3
    assert MORLET_OMEGA0 == 5.0
    assert NUM_BRANCHES == 5
    assert model.parameter_count == 56_410
    assert sum(int(np.prod(v.shape)) for v in model.non_trainable_variables) == 0
    assert sum(
        int(np.prod(variable.shape))
        for branch in model.cell.branches
        for variable in branch.trainable_variables
    ) == 1_480
    assert model.cell.branch_spin_kernel.shape == (5, 8, 4)
    assert model.cell.branch_state_kernel.shape == (5, 8, 4)
    assert model.cell.branch_state_coefficients.shape == (5, 16)
    assert model.cell.candidate_spin_weight.shape == (40, 64)
    assert model.cell.update_spin_weight.shape == (40, 64)
    assert model.cell.candidate_hidden_kernel.shape == (256, 64)
    assert model.cell.update_hidden_kernel.shape == (256, 64)
    assert model.cell.merge_kernel.shape == (256, 64)


def test_morlet_layer_matches_the_declared_formula():
    layer = MorletWavKANLayer(units=2, num_wavelets=2, omega0=5.0, seed=103)
    inputs = tf.constant([[0.25, -0.5], [1.0, 0.75]], tf.float32)
    layer.build((None, 2))
    log_scale = np.asarray(
        [
            [[0.0, np.log(2.0)], [np.log(0.5), 0.0]],
            [[np.log(1.5), np.log(0.75)], [0.0, np.log(1.25)]],
        ],
        np.float32,
    )
    translation = np.asarray(
        [
            [[0.0, 0.5], [-0.25, 0.25]],
            [[0.1, -0.2], [0.3, 0.0]],
        ],
        np.float32,
    )
    weight = np.asarray(
        [
            [[0.2, -0.4], [0.6, 0.1]],
            [[-0.3, 0.5], [0.25, -0.2]],
        ],
        np.float32,
    )
    bias = np.asarray([0.05, -0.1], np.float32)
    layer.log_scale.assign(log_scale)
    layer.translation.assign(translation)
    layer.wavelet_weight.assign(weight)
    layer.bias.assign(bias)
    actual = layer(inputs).numpy()
    scale = np.exp(log_scale) + keras.backend.epsilon()
    standardized = (
        inputs.numpy()[:, None, :, None] - translation[None, :, :, :]
    ) / scale[None, :, :, :]
    wavelet = np.cos(5.0 * standardized) * np.exp(-0.5 * standardized**2)
    expected = np.sum(wavelet * weight[None, :, :, :], axis=(2, 3)) + bias
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_wavelet_parameter_shapes_initial_scale_and_minimal_source():
    layer = MorletWavKANLayer(seed=107)
    layer.build((None, BRANCH_INPUT_DIM))
    assert layer.log_scale.shape == (8, 4, 3)
    assert layer.translation.shape == (8, 4, 3)
    assert layer.wavelet_weight.shape == (8, 4, 3)
    assert layer.bias.shape == (8,)
    np.testing.assert_allclose(layer.translation.numpy(), 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(layer.log_scale.numpy(), 0.0, rtol=0.0, atol=0.0)
    scale = tf.exp(layer.log_scale).numpy() + keras.backend.epsilon()
    assert np.all(scale > 1.0)
    source = inspect.getsource(MorletWavKANLayer)
    assert "BatchNormalization" not in source
    assert "clip_by_value" not in source
    assert "nan_to_num" not in source
    assert "try:" not in source


def test_cell_shapes_and_branch_context():
    batch_size = 3
    cell = WavGRUCell(seed=109)
    spin_inputs = tuple(tf.zeros((batch_size, 2), tf.float32) for _ in range(4))
    hidden_states = tuple(
        tf.zeros((batch_size, HIDDEN_UNITS), tf.float32) for _ in range(4)
    )
    branch_states = cell.initial_branch_states(batch_size)
    hidden, new_branch_states = cell(
        spin_inputs, hidden_states, branch_states, training=False
    )
    branch_context, direct_branch_states = cell.branch_forward(
        tf.concat(spin_inputs, axis=1), branch_states, training=False
    )
    assert hidden.shape == (batch_size, HIDDEN_UNITS)
    assert branch_context.shape == (batch_size, NUM_BRANCHES * BRANCH_OUTPUT_DIM)
    assert [tuple(state.shape) for state in new_branch_states] == [
        (batch_size, BRANCH_OUTPUT_DIM)
    ] * NUM_BRANCHES
    assert [tuple(state.shape) for state in direct_branch_states] == [
        (batch_size, BRANCH_OUTPUT_DIM)
    ] * NUM_BRANCHES


def test_configuration_to_logits_shape_finiteness_and_batch_independence():
    model = PeriodicWavGRU(3, seed=113)
    configurations = tf.constant(
        [
            [0, 1, 0, 1, 0, 1, 0, 1, 0],
            [1, 0, 1, 0, 1, 0, 1, 0, 1],
        ],
        tf.float32,
    )
    logits = model(configurations)
    assert logits.shape == (2, 9, 2)
    assert bool(tf.reduce_all(tf.math.is_finite(logits)))
    alone = model(configurations[:1])
    np.testing.assert_allclose(alone[0], logits[0], rtol=0.0, atol=1e-6)


def test_logits_respect_the_snake_prefix_boundary():
    model = PeriodicWavGRU(3, seed=127)
    first = np.zeros((9,), np.float32)
    second = first.copy()
    changed_snake_position = 4
    second[model.scan_indices.numpy()[changed_snake_position:]] = 1.0
    logits = model(tf.constant(np.stack((first, second))))
    snake_logits = tf.gather(logits, model.scan_indices, axis=1)
    np.testing.assert_allclose(
        snake_logits[0, : changed_snake_position + 1],
        snake_logits[1, : changed_snake_position + 1],
        rtol=0.0,
        atol=1e-6,
    )


def test_every_trainable_variable_has_a_finite_nonzero_gradient():
    model = PeriodicWavGRU(3, seed=131)
    configurations = tf.constant(
        [
            [0, 1, 0, 1, 1, 0, 1, 0, 1],
            [1, 0, 1, 0, 0, 1, 0, 1, 0],
        ],
        tf.float32,
    )
    weights = tf.reshape(tf.range(1, 37, dtype=tf.float32), (2, 9, 2))
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(model(configurations) * weights)
    gradients = tape.gradient(loss, model.trainable_variables)
    assert all(gradient is not None for gradient in gradients)
    assert all(bool(tf.reduce_all(tf.math.is_finite(gradient))) for gradient in gradients)
    assert all(float(tf.linalg.global_norm([gradient])) > 0.0 for gradient in gradients)


def test_sampler_and_log_wavefunction_interfaces_and_exact_normalization():
    model = PeriodicWavGRU(2, seed=137)
    samples = model.sample(32)
    log_probabilities, log_amplitudes = model.log_probsamps(samples)
    assert samples.shape == (32, 4)
    assert set(np.unique(samples.numpy())).issubset({0.0, 1.0})
    assert log_probabilities.shape == (32,)
    assert log_probabilities.dtype == tf.float32
    assert log_amplitudes.shape == (32,)
    assert log_amplitudes.dtype == tf.complex64
    np.testing.assert_allclose(
        tf.math.real(log_amplitudes),
        0.5 * log_probabilities,
        rtol=0.0,
        atol=0.0,
    )
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    all_log_probabilities, _ = model.log_probsamps(configurations)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(all_log_probabilities)),
        1.0,
        rtol=1e-6,
        atol=1e-6,
    )
    assert model.parameter_count == 56_410
