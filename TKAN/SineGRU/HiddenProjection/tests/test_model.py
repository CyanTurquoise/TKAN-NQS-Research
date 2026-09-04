import itertools

import numpy as np
import tensorflow as tf

from SineGRU.HiddenProjection import (
    BRANCH_INPUT_DIM,
    BRANCH_OUTPUT_DIM,
    GRID_SIZE,
    HIDDEN_UNITS,
    NUM_BRANCHES,
    HiddenProjectionSineGRUCell,
    PeriodicHiddenProjectionSineGRU,
)


def test_locked_architecture_and_parameter_count():
    model = PeriodicHiddenProjectionSineGRU(2, seed=101)
    model(tf.zeros((1, 4), tf.float32))
    assert HIDDEN_UNITS == 64
    assert BRANCH_INPUT_DIM == 4
    assert BRANCH_OUTPUT_DIM == 8
    assert GRID_SIZE == 8
    assert NUM_BRANCHES == 5
    assert model.parameter_count == 61_530
    assert sum(int(np.prod(v.shape)) for v in model.non_trainable_variables) == 160
    assert model.cell.branch_spin_kernel.shape == (5, 8, 4)
    assert model.cell.branch_state_kernel.shape == (5, 8, 4)
    assert model.cell.branch_state_coefficients.shape == (5, 16)
    assert model.cell.candidate_spin_weight.shape == (40, 64)
    assert model.cell.update_spin_weight.shape == (40, 64)
    assert model.cell.branch_hidden_kernel.shape == (5, 256, 4)
    assert model.cell.candidate_hidden_kernel.shape == (256, 64)
    assert model.cell.update_hidden_kernel.shape == (256, 64)
    assert model.cell.merge_kernel.shape == (256, 64)


def test_cell_shapes_and_branch_context():
    batch_size = 3
    cell = HiddenProjectionSineGRUCell(seed=103)
    spin_inputs = tuple(tf.zeros((batch_size, 2), tf.float32) for _ in range(4))
    hidden_states = tuple(
        tf.zeros((batch_size, HIDDEN_UNITS), tf.float32) for _ in range(4)
    )
    branch_states = cell.initial_branch_states(batch_size)
    hidden, new_branch_states = cell(
        spin_inputs, hidden_states, branch_states, training=False
    )
    branch_context, direct_branch_states = cell.branch_forward(
        tf.concat(spin_inputs, axis=1),
        tf.concat(hidden_states, axis=1),
        branch_states,
        training=False,
    )
    assert hidden.shape == (batch_size, HIDDEN_UNITS)
    assert branch_context.shape == (
        batch_size,
        NUM_BRANCHES * BRANCH_OUTPUT_DIM,
    )
    assert [tuple(state.shape) for state in new_branch_states] == [
        (batch_size, BRANCH_OUTPUT_DIM)
    ] * NUM_BRANCHES
    assert [tuple(state.shape) for state in direct_branch_states] == [
        (batch_size, BRANCH_OUTPUT_DIM)
    ] * NUM_BRANCHES


def test_branch_outputs_depend_on_spatial_hidden_context():
    batch_size = 2
    cell = HiddenProjectionSineGRUCell(seed=105)
    spin_inputs = tuple(
        tf.zeros((batch_size, 2), tf.float32) for _ in range(4)
    )
    hidden_states = tuple(
        tf.zeros((batch_size, HIDDEN_UNITS), tf.float32) for _ in range(4)
    )
    spin_context = tf.zeros((batch_size, 8), tf.float32)
    branch_states = cell.initial_branch_states(batch_size)
    cell(spin_inputs, hidden_states, branch_states, training=False)
    zero_hidden = tf.zeros((batch_size, 256), tf.float32)
    nonzero_hidden = tf.reshape(
        tf.range(batch_size * 256, dtype=tf.float32),
        (batch_size, 256),
    ) / 256.0
    zero_outputs, _ = cell.branch_forward(
        spin_context,
        zero_hidden,
        branch_states,
        training=False,
    )
    nonzero_outputs, _ = cell.branch_forward(
        spin_context,
        nonzero_hidden,
        branch_states,
        training=False,
    )
    assert bool(tf.reduce_any(zero_outputs != nonzero_outputs))


def test_configuration_to_logits_shape_and_finiteness():
    model = PeriodicHiddenProjectionSineGRU(3, seed=107)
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


def test_batch_independence():
    model = PeriodicHiddenProjectionSineGRU(2, seed=109)
    target = tf.constant([[0, 1, 1, 0]], tf.float32)
    companions = tf.constant(
        [
            [1, 1, 1, 1],
            [0, 0, 0, 0],
            [1, 0, 1, 0],
        ],
        tf.float32,
    )
    alone = model(target)
    batched = model(tf.concat((target, companions), axis=0))
    np.testing.assert_allclose(alone[0], batched[0], rtol=0.0, atol=1e-6)


def test_logits_respect_the_snake_prefix_boundary():
    model = PeriodicHiddenProjectionSineGRU(3, seed=113)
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
    model = PeriodicHiddenProjectionSineGRU(3, seed=127)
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


def test_sampler_and_log_wavefunction_interfaces():
    model = PeriodicHiddenProjectionSineGRU(2, seed=131)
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
    np.testing.assert_allclose(
        tf.math.imag(log_amplitudes),
        tf.zeros_like(log_probabilities),
        rtol=0.0,
        atol=0.0,
    )
    assert model.parameter_count == 61_530


def test_exact_l2_probability_normalization():
    model = PeriodicHiddenProjectionSineGRU(2, seed=137)
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    log_probabilities, _ = model.log_probsamps(configurations)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(log_probabilities)),
        1.0,
        rtol=1e-6,
        atol=1e-6,
    )


def test_nqs_has_no_hamiltonian_or_vmc_interface():
    model = PeriodicHiddenProjectionSineGRU(2, seed=139)
    assert not hasattr(model, "hamiltonian")
    assert "train_step" not in PeriodicHiddenProjectionSineGRU.__dict__
