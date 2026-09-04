"""Contracts for the exact-MOD Option 5 and best-bare TKAN arms."""

import inspect
import itertools

import numpy as np
import tensorflow as tf

from protocol import ARM_CONFIGS, experiment_protocol
from run_tkan_arm import HeisenbergHamiltonian, make_train_step
from tkan_modulus_models import (
    BestBareExactModulusNQS,
    ExactModulusOutputMixin,
    HalfForgetBiasInitNQS,
    Option5ExactModulusNQS,
    SnakeTKANOptionNQS,
)


def all_l2_configurations():
    return tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )


def assert_variables_identical(parent, variant):
    assert len(parent.trainable_variables) == len(variant.trainable_variables)
    for parent_variable, variant_variable in zip(
        parent.trainable_variables,
        variant.trainable_variables,
    ):
        assert parent_variable.shape == variant_variable.shape
        np.testing.assert_allclose(
            parent_variable.numpy(),
            variant_variable.numpy(),
            rtol=0.0,
            atol=0.0,
        )


def test_exact_modulus_equation_scale_invariance_and_zero_boundary():
    raw = tf.constant(((1.0, 2.0), (-3.0, 4.0)), tf.float32)
    expected = np.asarray(((0.2, 0.8), (0.36, 0.64)), np.float32)
    probabilities = ExactModulusOutputMixin.modulus_probabilities(raw)
    np.testing.assert_allclose(probabilities, expected, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(
        tf.reduce_sum(probabilities, axis=1),
        np.ones((2,), np.float32),
        rtol=0.0,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        ExactModulusOutputMixin.modulus_probabilities(37.0 * raw),
        probabilities,
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        ExactModulusOutputMixin.modulus_probabilities(-3.0 * raw),
        probabilities,
        rtol=1e-6,
        atol=1e-7,
    )
    assert bool(
        tf.reduce_all(
            tf.math.is_nan(
                ExactModulusOutputMixin.modulus_probabilities(
                    tf.zeros((1, 2), tf.float32)
                )
            )
        )
    )


def test_option5_parent_parameters_and_initial_values_are_unchanged():
    parent = SnakeTKANOptionNQS(
        lattice_size=2,
        option_id="option_05_wide_sine",
        units=128,
        seed=101,
    )
    variant = Option5ExactModulusNQS(2, 128, 101)
    assert parent.parameter_count == variant.parameter_count == 57_828
    assert_variables_identical(parent, variant)


def test_best_bare_parent_parameters_and_initial_values_are_unchanged():
    parent = HalfForgetBiasInitNQS(2, 128, 101)
    variant = BestBareExactModulusNQS(2, 128, 101)
    assert parent.parameter_count == variant.parameter_count == 60_475
    assert_variables_identical(parent, variant)
    np.testing.assert_allclose(
        variant.cell.bias[128:256],
        np.full((128,), 0.5, np.float32),
        rtol=0.0,
        atol=0.0,
    )


def test_tkan_modulus_wavefunctions_are_normalized_and_batch_independent():
    configurations = all_l2_configurations()
    for model in (
        Option5ExactModulusNQS(2, 8, 101),
        BestBareExactModulusNQS(2, 8, 101),
    ):
        log_probability, log_psi = model.log_probsamps(configurations)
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
        single_probability, single_psi = model.log_probsamps(configurations[:1])
        np.testing.assert_allclose(
            log_probability[:1],
            single_probability,
            rtol=0.0,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            log_psi[:1],
            single_psi,
            rtol=0.0,
            atol=1e-6,
        )


def test_one_finite_vmc_update_for_each_tkan_modulus_arm():
    for model_class, seed in (
        (Option5ExactModulusNQS, 107),
        (BestBareExactModulusNQS, 109),
    ):
        model = model_class(2, 8, seed)
        optimizer = tf.keras.optimizers.Adam(5e-4)
        before = [variable.numpy().copy() for variable in model.trainable_variables]
        outputs = make_train_step(
            model,
            HeisenbergHamiltonian(2),
            optimizer,
            samples_per_step=16,
        )()
        assert all(np.all(np.isfinite(output.numpy())) for output in outputs)
        assert any(
            np.any(previous != variable.numpy())
            for previous, variable in zip(before, model.trainable_variables)
        )


def test_protocol_and_source_contain_no_defensive_modification():
    for arm_id in ("option5_mod", "best_bare_mod"):
        protocol = experiment_protocol(arm_id, {})
        change = protocol["isolated_change"]
        assert change["denominator_epsilon"] is None
        assert change["probability_floor"] is None
        assert change["probability_clipping"] is False
        assert change["automatic_nan_repair"] is False
        assert change["softmax_mod_mixture"] is False
        assert protocol["steps"] == 500
        assert protocol["samples_per_step"] == 100
        assert protocol["learning_rate"] == 5e-4
        assert protocol["seed"] == 101
        assert protocol["parameter_count"] == ARM_CONFIGS[arm_id]["parameter_count"]
    source = inspect.getsource(ExactModulusOutputMixin)
    assert "clip_by_value" not in source
    assert "nan_to_num" not in source
    assert "epsilon" not in source
