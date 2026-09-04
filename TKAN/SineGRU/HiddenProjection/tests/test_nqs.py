import inspect
import itertools

import numpy as np
import tensorflow as tf

from SineGRU.HiddenProjection import PeriodicHiddenProjectionSineGRUNQS


def test_faithful_moss_interface_and_complex_parameter_count():
    model = PeriodicHiddenProjectionSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=149,
    )
    assert model.Nx == 2
    assert model.Ny == 2
    assert model.N_spins == 4
    assert model.local_hilbert_space == 2
    assert model.use_complex is True
    assert model.h_symmetries is False
    assert model.rnn is model.cell
    assert model.dense is model.readout
    assert model.dense_phase.kernel.shape == (64, 2)
    assert model.dense_phase.bias.shape == (2,)
    assert model.parameter_count == 61_660
    assert sum(int(np.prod(v.shape)) for v in model.rnn.trainable_variables) == 61_400
    assert sum(int(np.prod(v.shape)) for v in model.dense.trainable_variables) == 130
    assert sum(int(np.prod(v.shape)) for v in model.dense_phase.trainable_variables) == 130
    assert list(inspect.signature(model.log_probsamps).parameters) == [
        "samples",
        "symmetrize",
        "parity",
    ]


def test_complex_sampler_and_unconstrained_log_wavefunction():
    model = PeriodicHiddenProjectionSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=151,
    )
    samples = model.sample(32)
    log_probabilities, log_amplitudes = model.log_probsamps(
        samples,
        symmetrize=False,
        parity=False,
    )
    assert samples.shape == (32, 4)
    assert set(np.unique(samples.numpy())).issubset({0.0, 1.0})
    assert log_probabilities.shape == (32,)
    assert log_amplitudes.shape == (32,)
    assert log_probabilities.dtype == tf.float32
    assert log_amplitudes.dtype == tf.complex64
    assert bool(tf.reduce_all(tf.math.is_finite(log_probabilities)))
    assert bool(tf.reduce_all(tf.math.is_finite(tf.math.real(log_amplitudes))))
    assert bool(tf.reduce_all(tf.math.is_finite(tf.math.imag(log_amplitudes))))
    np.testing.assert_allclose(
        tf.math.real(log_amplitudes),
        0.5 * log_probabilities,
        rtol=0.0,
        atol=0.0,
    )


def test_u1_is_disabled_and_all_configurations_remain_normalized():
    model = PeriodicHiddenProjectionSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=157,
    )
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    log_probabilities, _ = model.log_probsamps(
        configurations,
        symmetrize=False,
        parity=False,
    )
    assert bool(tf.reduce_all(tf.math.is_finite(log_probabilities)))
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(log_probabilities)),
        1.0,
        rtol=1e-6,
        atol=1e-6,
    )


def test_phase_head_has_no_marshall_phase_offset():
    model = PeriodicHiddenProjectionSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=163,
    )
    model.dense_phase.kernel.assign(tf.zeros_like(model.dense_phase.kernel))
    model.dense_phase.bias.assign(tf.constant((0.25, -0.5), tf.float32))
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    _, log_amplitudes = model.log_probsamps(
        configurations,
        symmetrize=False,
        parity=False,
    )
    phase_zero = np.pi * tf.nn.softsign(tf.constant(0.25, tf.float32))
    phase_one = np.pi * tf.nn.softsign(tf.constant(-0.5, tf.float32))
    num_ones = tf.reduce_sum(configurations, axis=1)
    expected_phases = (4.0 - num_ones) * phase_zero + num_ones * phase_one
    np.testing.assert_allclose(
        tf.math.imag(log_amplitudes),
        expected_phases,
        rtol=1e-6,
        atol=1e-6,
    )
