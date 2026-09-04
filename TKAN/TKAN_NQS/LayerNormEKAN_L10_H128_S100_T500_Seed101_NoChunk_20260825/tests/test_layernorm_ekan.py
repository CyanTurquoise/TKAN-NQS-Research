"""Focused contracts for the fresh LayerNorm Z2-EKAN run."""

import numpy as np
import tensorflow as tf

from protocol import (
    EXPECTED_EFFECTIVE_PARAMETER_COUNT,
    EXPECTED_RAW_PARAMETER_COUNT,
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
    build_model,
    make_train_step,
    verified_sources,
)


def swap_pairs(values):
    shape = tf.shape(values)
    paired = tf.reshape(values, (shape[0], shape[1] // 2, 2))
    return tf.reshape(tf.reverse(paired, axis=(2,)), shape)


def test_locked_protocol_sources_and_parameter_counts():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert len(verified_sources()) == 5
    model = build_model()
    assert model.parameter_count == EXPECTED_RAW_PARAMETER_COUNT
    assert model.effective_parameter_count == EXPECTED_EFFECTIVE_PARAMETER_COUNT


def test_protocol_has_layernorm_z2_and_no_marshall():
    protocol = experiment_protocol(verified_sources())
    assert protocol["structural_config"]["branch_count"] == 5
    assert protocol["structural_config"]["normalization"] == "trainable_z2_pair_tied_layernorm"
    assert protocol["global_spin_flip_z2"] is True
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spin_parity_orbit_averaging"] is False


def test_pair_tied_layernorm_is_z2_equivariant():
    model = build_model(lattice_size=2, units=8, seed=101)
    normalization = model.cell.branches[0].normalization
    values = tf.constant([[0.3, -1.1, 2.2, 0.7], [-0.4, 0.8, 1.3, -2.0]])
    actual = normalization(swap_pairs(values))
    expected = swap_pairs(normalization(values))
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-6, atol=1e-6)


def test_one_full_batch_update_is_finite():
    model = build_model(lattice_size=2, units=8, seed=101)
    samples = model.sample(4)
    log_probabilities, log_amplitudes = model.log_probsamps(samples)
    assert samples.shape == (4, 4)
    assert np.all(np.isfinite(log_probabilities.numpy()))
    assert np.all(np.isfinite(log_amplitudes.numpy()))
    hamiltonian = HeisenbergHamiltonian(2)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(model, hamiltonian, optimizer, samples_per_step=4)()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
