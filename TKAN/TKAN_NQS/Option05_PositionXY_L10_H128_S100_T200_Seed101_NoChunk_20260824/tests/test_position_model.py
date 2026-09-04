import itertools

import numpy as np
import tensorflow as tf

from model import PositionSnakeTKANNQS
from physics import HeisenbergHamiltonian
from protocol import (
    CONNECTED_CONFIGURATIONS_PER_UPDATE,
    LATTICE_SIZE,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
)
from train import make_train_step
from verify_sources import verified_source_manifest


def test_locked_protocol_and_source_dependencies():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 200
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert CONNECTED_CONFIGURATIONS_PER_UPDATE == 20_000
    assert len(verified_source_manifest()) == 6


def test_position_order_input_shapes_and_parameter_count():
    model = PositionSnakeTKANNQS(lattice_size=2, units=128, seed=101)
    np.testing.assert_array_equal(model.scan_indices.numpy(), [0, 2, 3, 1])
    np.testing.assert_allclose(
        model.scan_positions.numpy(),
        [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
    )
    assert tuple(model.cell.kernel.shape) == (4, 384)
    assert tuple(model.cell.sub_tkan_recurrent_kernel_inputs.shape) == (5, 4, 4)
    assert model.parameter_count == 58_636


def test_exact_autoregressive_normalization_and_sample_score_shapes():
    model = PositionSnakeTKANNQS(lattice_size=2, units=8, seed=101)
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    log_probabilities, log_amplitudes = model.log_probsamps(configurations)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(log_probabilities)).numpy(),
        1.0,
        rtol=1e-5,
        atol=1e-5,
    )
    samples = model.sample(7)
    sampled_log_probabilities, sampled_log_amplitudes = model.log_probsamps(samples)
    assert tuple(samples.shape) == (7, 4)
    assert tuple(sampled_log_probabilities.shape) == (7,)
    assert tuple(sampled_log_amplitudes.shape) == (7,)
    assert log_amplitudes.dtype == tf.complex64


def test_one_full_batch_vmc_update_is_finite():
    model = PositionSnakeTKANNQS(lattice_size=2, units=8, seed=101)
    hamiltonian = HeisenbergHamiltonian(2)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    before = [variable.numpy().copy() for variable in model.trainable_variables]
    values = make_train_step(
        model,
        hamiltonian,
        optimizer,
        samples_per_step=4,
    )()
    assert all(bool(tf.reduce_all(tf.math.is_finite(value))) for value in values)
    assert any(
        np.any(old != variable.numpy())
        for old, variable in zip(before, model.trainable_variables)
    )
