"""Contracts for original periodic Moss H70 with exact MOD conditionals."""

import inspect
import itertools

import numpy as np
import tensorflow as tf

from moss_modulus_model import (
    MDPeriodic,
    MossExactModulusNQS,
    periodic_cMDRNNWavefunction,
)
from protocol import ARM_CONFIGS, experiment_protocol


def build_parent(lattice_size=2, units=8, seed=101):
    return periodic_cMDRNNWavefunction(
        systemsize_x=lattice_size,
        systemsize_y=lattice_size,
        units=units,
        local_hilbert_space=2,
        cell=MDPeriodic,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
        kernel_initializer="glorot_uniform",
        tf_dtype=tf.float32,
    )


def build_variant(lattice_size=2, units=8, seed=101):
    return MossExactModulusNQS(
        systemsize_x=lattice_size,
        systemsize_y=lattice_size,
        units=units,
        local_hilbert_space=2,
        cell=MDPeriodic,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
        kernel_initializer="glorot_uniform",
        tf_dtype=tf.float32,
    )


def variables(model):
    return (
        list(model.rnn.trainable_variables)
        + list(model.dense.trainable_variables)
        + list(model.dense_phase.trainable_variables)
    )


def all_l2_configurations():
    return tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )


def test_exact_modulus_equation_scale_invariance_and_zero_boundary():
    raw = tf.constant(((1.0, 2.0), (-3.0, 4.0)), tf.float32)
    expected = np.asarray(((0.2, 0.8), (0.36, 0.64)), np.float32)
    probabilities = MossExactModulusNQS.modulus_probabilities(raw)
    np.testing.assert_allclose(probabilities, expected, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(
        MossExactModulusNQS.modulus_probabilities(37.0 * raw),
        probabilities,
        rtol=1e-6,
        atol=1e-7,
    )
    assert bool(
        tf.reduce_all(
            tf.math.is_nan(
                MossExactModulusNQS.modulus_probabilities(
                    tf.zeros((1, 2), tf.float32)
                )
            )
        )
    )


def test_moss_parent_parameters_and_initial_values_are_unchanged():
    configurations = all_l2_configurations()
    parent = build_parent(seed=103)
    parent.log_probsamps(configurations, symmetrize=False, parity=False)
    variant = build_variant(seed=103)
    variant.log_probsamps(configurations, symmetrize=False, parity=False)
    parent_variables = variables(parent)
    variant_variables = variables(variant)
    assert len(parent_variables) == len(variant_variables)
    for parent_variable, variant_variable in zip(
        parent_variables,
        variant_variables,
    ):
        assert parent_variable.shape == variant_variable.shape
        np.testing.assert_allclose(
            parent_variable.numpy(),
            variant_variable.numpy(),
            rtol=0.0,
            atol=0.0,
        )


def test_h70_parameter_count_and_exact_probability_normalization():
    model = build_variant(lattice_size=2, units=70, seed=105)
    configurations = all_l2_configurations()
    log_probability, log_psi = model.log_probsamps(
        configurations,
        symmetrize=False,
        parity=False,
    )
    count = sum(int(np.prod(variable.shape)) for variable in variables(model))
    assert count == ARM_CONFIGS["moss_h70_mod"]["parameter_count"]
    assert np.all(np.isfinite(log_probability.numpy()))
    assert np.all(np.isfinite(log_psi.numpy()))
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(log_probability)),
        1.0,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tf.math.real(log_psi),
        0.5 * log_probability,
        rtol=0.0,
        atol=0.0,
    )


def test_moss_modulus_is_batch_independent_and_has_finite_gradients():
    model = build_variant(seed=107)
    configurations = all_l2_configurations()
    with tf.GradientTape() as tape:
        log_probability, log_psi = model.log_probsamps(
            configurations,
            symmetrize=False,
            parity=False,
        )
        weights = tf.cast(tf.range(1, 17), tf.float32)
        loss = tf.reduce_sum(weights * log_probability)
        loss += tf.reduce_sum((weights**2) * tf.math.imag(log_psi))
    gradients = tape.gradient(loss, variables(model))
    assert all(gradient is not None for gradient in gradients)
    assert all(np.all(np.isfinite(gradient.numpy())) for gradient in gradients)
    single_probability, single_psi = model.log_probsamps(
        configurations[:1],
        symmetrize=False,
        parity=False,
    )
    np.testing.assert_allclose(
        log_probability[:1],
        single_probability,
        rtol=0.0,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        log_psi[:1],
        single_psi,
        rtol=0.0,
        atol=2e-5,
    )


def test_protocol_and_source_contain_no_defensive_modification():
    protocol = experiment_protocol("moss_h70_mod", {})
    change = protocol["isolated_change"]
    assert change["denominator_epsilon"] is None
    assert change["probability_floor"] is None
    assert change["probability_clipping"] is False
    assert change["automatic_nan_repair"] is False
    assert change["softmax_mod_mixture"] is False
    source = inspect.getsource(MossExactModulusNQS)
    assert "clip_by_value" not in source
    assert "nan_to_num" not in source
    assert "epsilon" not in source
