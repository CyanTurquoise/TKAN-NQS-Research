import inspect

import numpy as np
import tensorflow as tf

from SineGRU import PeriodicSineGRUNQS
from modulus_nqs import ModulusPeriodicSineGRUNQS
from natural_gradient import (
    conjugate_gradient_sr,
    log_derivative_jacobians,
    make_natural_gradient_step,
    minsr_solve,
    real_sr_system,
)
from physics import BarePeriodicHeisenbergHamiltonian
from protocol import (
    CG_MAX_ITERATIONS,
    CG_RELATIVE_TOLERANCE,
    DAMPING,
    EXPECTED_PARAMETER_COUNT,
    LEARNING_RATE,
    VARIANTS,
    experiment_protocol,
)


def test_locked_protocols():
    for variant in VARIANTS:
        protocol = experiment_protocol(variant, {})
        assert protocol["lattice_size"] == 10
        assert protocol["samples_per_step"] == 100
        assert protocol["steps"] == 500
        assert protocol["learning_rate"] == 5e-4
        assert protocol["damping"] == 0.1
        assert protocol["seed"] == 101
        assert protocol["parameter_count"] == 56_540
        assert protocol["parameters_added_by_optimizer"] == 0
        assert protocol["use_complex"] is True
        assert protocol["apply_marshall_sign"] is False
        assert protocol["h_symmetries_u1"] is False
        assert protocol["l_symmetries_c4v"] is False
        assert protocol["gradient_clip"] is None
        assert protocol["probability_clip"] is None
        assert protocol["automatic_nan_repair"] is False


def test_sr_and_minsr_linear_algebra_identity():
    generator = np.random.default_rng(211)
    derivative_matrix = tf.constant(generator.normal(size=(8, 23)), tf.float64)
    target = tf.constant(generator.normal(size=(8,)), tf.float64)
    sr, iterations, sr_residual, _ = conjugate_gradient_sr(
        derivative_matrix,
        target,
        tf.constant(0.1, tf.float64),
        200,
        tf.constant(1e-12, tf.float64),
    )
    minsr, _, minsr_residual, _ = minsr_solve(
        derivative_matrix,
        target,
        tf.constant(0.1, tf.float64),
    )
    np.testing.assert_allclose(sr, minsr, rtol=1e-9, atol=1e-10)
    assert int(iterations) <= 23
    assert float(sr_residual) < 1e-9
    assert float(minsr_residual) < 1e-9


def test_real_sr_force_matches_the_vmc_gradient():
    tf.keras.utils.set_random_seed(223)
    model = PeriodicSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=223,
    )
    samples = tf.constant(
        ((0.0, 1.0, 1.0, 0.0), (1.0, 0.0, 0.0, 1.0),
         (0.0, 0.0, 1.0, 1.0), (1.0, 1.0, 0.0, 0.0)),
        tf.float32,
    )
    local_energies = tf.constant(
        (1.0 + 0.2j, -0.4 + 0.7j, 0.3 - 0.5j, -0.9 - 0.1j),
        tf.complex64,
    )
    with tf.GradientTape() as tape:
        _, log_amplitudes = model.log_probsamps(
            samples,
            symmetrize=False,
            parity=False,
        )
        centered = local_energies - tf.reduce_mean(local_energies)
        loss = 2.0 * tf.math.real(
            tf.reduce_mean(tf.math.conj(log_amplitudes) * centered)
        )
    expected = tf.concat(
        [tf.reshape(gradient, (-1,)) for gradient in tape.gradient(
            loss,
            model.trainable_variables,
        )],
        axis=0,
    )
    real_jacobian, imaginary_jacobian, _, _ = log_derivative_jacobians(
        model,
        samples,
    )
    derivative_matrix, target = real_sr_system(
        real_jacobian,
        imaginary_jacobian,
        local_energies,
    )
    observed = tf.linalg.matvec(derivative_matrix, target, transpose_a=True)
    np.testing.assert_allclose(observed, expected, rtol=2e-5, atol=2e-5)


def test_one_update_for_every_model_and_optimizer():
    hamiltonian = BarePeriodicHeisenbergHamiltonian(2)
    for index, variant in enumerate(VARIANTS):
        tf.keras.utils.set_random_seed(227 + index)
        output_name, method = variant.split("_")
        model_class = (
            PeriodicSineGRUNQS
            if output_name == "softmax"
            else ModulusPeriodicSineGRUNQS
        )
        model = model_class(
            2,
            use_complex=True,
            h_symmetries=False,
            seed=227 + index,
        )
        assert model.parameter_count == EXPECTED_PARAMETER_COUNT
        before = [variable.numpy().copy() for variable in model.trainable_variables]
        outputs = make_natural_gradient_step(
            model,
            hamiltonian,
            method,
            4,
            LEARNING_RATE,
            DAMPING,
            CG_MAX_ITERATIONS,
            CG_RELATIVE_TOLERANCE,
        )()
        assert all(
            bool(tf.reduce_all(tf.math.is_finite(tf.cast(output, tf.float64))))
            for output in outputs
        )
        changed = any(
            np.any(reference != variable.numpy())
            for reference, variable in zip(before, model.trainable_variables)
        )
        if float(outputs[4]) > 0.0:
            assert changed
        else:
            assert float(outputs[6]) == 0.0


def test_no_clipping_fallback_or_nan_repair():
    source = inspect.getsource(make_natural_gradient_step)
    assert "clip_by" not in source
    assert "nan_to_num" not in source
    assert "try:" not in source
    assert "except" not in source
