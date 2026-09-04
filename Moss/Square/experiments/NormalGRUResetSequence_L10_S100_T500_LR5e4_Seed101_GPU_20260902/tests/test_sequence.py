"""Focused contracts for the Moss-interface normal-GRU/reset sequence."""

import hashlib
import importlib.util
import inspect
import itertools
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parents[1]
SQUARE = PROJECT.parents[1]
SOURCE = PROJECT / "source"
sys.path.insert(0, str(SOURCE))

from energy import get_Heisenberg_Energy_Vectorized_square
from interactions import buildlattice_square
from RNN import (
    MDPeriodic,
    MDStandardGRU,
    MDStandardGRUKANReset,
    periodic_cMDRNNWavefunction,
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_model(cell, units, seed=101):
    model = periodic_cMDRNNWavefunction(
        systemsize_x=2,
        systemsize_y=2,
        units=units,
        local_hilbert_space=2,
        cell=cell,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
        tf_dtype=tf.float32,
    )
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    model.log_probsamps(configurations, symmetrize=False, parity=False)
    return model


def trainable_variables(model):
    return (
        list(model.rnn.trainable_variables)
        + list(model.dense.trainable_variables)
        + list(model.dense_phase.trainable_variables)
    )


def parameter_count(model):
    return int(sum(np.prod(variable.shape) for variable in trainable_variables(model)))


def test_preserved_source_files_are_byte_identical():
    for name in ("energy.py", "interactions.py", "logger.py", "symmetries.py", "utils.py"):
        assert sha256(SOURCE / name) == sha256(SQUARE / name)


def test_original_mdperiodic_class_is_unchanged():
    spec = importlib.util.spec_from_file_location("original_moss_rnn", SQUARE / "RNN.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert inspect.getsource(MDPeriodic) == inspect.getsource(module.MDPeriodic)
    model = build_model(MDPeriodic, 70)
    assert parameter_count(model) == 60_344


def test_four_direction_interface_and_parameter_counts():
    specifications = (
        (MDStandardGRU, 70, 36_474, 0),
        (MDStandardGRU, 91, 60_792, 0),
        (MDStandardGRUKANReset, 91, 66_072, 160),
    )
    for cell_class, units, expected, expected_nontrainable in specifications:
        cell = cell_class(num_units=units, local_hilbert_size=2, seed=109, name="test", dtype=tf.float32)
        inputs = tuple(tf.zeros((3, 2), tf.float32) for _ in range(4))
        states = tuple(tf.zeros((3, units), tf.float32) for _ in range(4))
        output, state = cell(inputs, states)
        assert output.shape == (3, units)
        assert state.shape == (3, units)
        model = build_model(cell_class, units, seed=109)
        assert parameter_count(model) == expected
        assert int(sum(np.prod(v.shape) for v in model.rnn.non_trainable_variables)) == expected_nontrainable


def test_h91_gru_and_reset_correction_start_from_identical_function():
    plain = build_model(MDStandardGRU, 91, seed=113)
    corrected = build_model(MDStandardGRUKANReset, 91, seed=113)
    for name in ("Wmerge", "Wz", "Uz", "bz", "Wr", "Ur", "br", "Wh", "Uh", "bh"):
        np.testing.assert_array_equal(
            getattr(plain.rnn, name).numpy(),
            getattr(corrected.rnn, name).numpy(),
        )
    np.testing.assert_array_equal(plain.dense.kernel.numpy(), corrected.dense.kernel.numpy())
    np.testing.assert_array_equal(plain.dense.bias.numpy(), corrected.dense.bias.numpy())
    np.testing.assert_array_equal(
        plain.dense_phase.kernel.numpy(), corrected.dense_phase.kernel.numpy()
    )
    np.testing.assert_array_equal(
        plain.dense_phase.bias.numpy(), corrected.dense_phase.bias.numpy()
    )
    np.testing.assert_array_equal(
        corrected.rnn.reset_kan_weight.numpy(),
        np.zeros((40, 91), np.float32),
    )
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    plain_logp, plain_logpsi = plain.log_probsamps(configurations, False, False)
    corrected_logp, corrected_logpsi = corrected.log_probsamps(configurations, False, False)
    np.testing.assert_array_equal(plain_logp.numpy(), corrected_logp.numpy())
    np.testing.assert_array_equal(plain_logpsi.numpy(), corrected_logpsi.numpy())


def test_reset_projection_gradient_then_branch_gradients_activate():
    model = build_model(MDStandardGRUKANReset, 91, seed=127)
    configurations = tf.constant(
        [[0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1]],
        tf.float32,
    )

    def gradients():
        with tf.GradientTape() as tape:
            logp, logpsi = model.log_probsamps(configurations, False, False)
            loss = tf.reduce_sum(logp) + tf.reduce_sum(tf.math.imag(logpsi))
        return tape.gradient(loss, trainable_variables(model))

    initial = gradients()
    gradient_map = {variable.name: gradient for variable, gradient in zip(trainable_variables(model), initial)}
    reset_gradient = gradient_map[model.rnn.reset_kan_weight.name]
    assert reset_gradient is not None
    assert bool(tf.reduce_all(tf.math.is_finite(reset_gradient)))
    assert float(tf.linalg.global_norm([reset_gradient])) > 0.0
    model.rnn.reset_kan_weight.assign(tf.ones_like(model.rnn.reset_kan_weight) * 0.01)
    active = gradients()
    branch_gradients = [
        gradient
        for variable, gradient in zip(trainable_variables(model), active)
        if "frequency_reset_kan" in variable.name or "amplitudes_reset_kan" in variable.name
    ]
    assert branch_gradients
    assert all(gradient is not None for gradient in branch_gradients)
    assert all(bool(tf.reduce_all(tf.math.is_finite(g))) for g in branch_gradients)
    assert any(float(tf.linalg.global_norm([g])) > 0.0 for g in branch_gradients)


def test_batch_independence_and_exact_l2_normalization():
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    for cell_class, units in (
        (MDStandardGRU, 70),
        (MDStandardGRU, 91),
        (MDStandardGRUKANReset, 91),
    ):
        model = build_model(cell_class, units, seed=131)
        target_logp, _ = model.log_probsamps(configurations[3:4], False, False)
        batch_logp, _ = model.log_probsamps(
            tf.concat((configurations[3:4], configurations[:3]), axis=0),
            False,
            False,
        )
        np.testing.assert_allclose(target_logp[0], batch_logp[0], rtol=0.0, atol=1e-6)
        logp, _ = model.log_probsamps(configurations, False, False)
        np.testing.assert_allclose(
            tf.reduce_sum(tf.exp(logp)),
            1.0,
            rtol=1e-6,
            atol=1e-6,
        )


def test_finite_clipped_vmc_update_for_each_new_cell():
    interactions = buildlattice_square(2, 2, bc="periodic")
    for index, (cell_class, units) in enumerate(
        ((MDStandardGRU, 70), (MDStandardGRU, 91), (MDStandardGRUKANReset, 91))
    ):
        model = build_model(cell_class, units, seed=149 + index)
        energy_function = get_Heisenberg_Energy_Vectorized_square(
            1.0,
            interactions,
            model.log_probsamps,
            marshall_sign=False,
            symmetrize=False,
            parity=False,
            tf_dtype=tf.float32,
        )
        variables = trainable_variables(model)
        optimizer = tf.keras.optimizers.Adam(5e-4)
        samples = model.sample(4)
        with tf.GradientTape() as tape:
            _, logpsi = model.log_probsamps(samples, False, False)
            local_energy = tf.stop_gradient(energy_function(samples, logpsi))
            cost = 2.0 * tf.math.real(
                tf.reduce_mean(tf.math.conj(logpsi) * local_energy)
                - tf.reduce_mean(tf.math.conj(logpsi)) * tf.reduce_mean(local_energy)
            )
        gradients = tape.gradient(cost, variables)
        gradients = [tf.clip_by_value(gradient, -10.0, 10.0) for gradient in gradients]
        optimizer.apply_gradients(zip(gradients, variables))
        assert bool(tf.math.is_finite(cost))
        assert bool(tf.reduce_all(tf.math.is_finite(tf.math.real(local_energy))))
        assert bool(tf.reduce_all(tf.math.is_finite(tf.math.imag(local_energy))))
        assert all(bool(tf.reduce_all(tf.math.is_finite(g))) for g in gradients)
