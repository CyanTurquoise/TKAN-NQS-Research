import itertools

import numpy as np
import pytest
import tensorflow as tf

from model import ExperimentalSnakeTKANNQS
from physics import HeisenbergHamiltonian
from protocol import OPTION_IDS
from train import make_train_step


EXPECTED_H128_PARAMETER_COUNTS = {
    "option_01_independent_init": 52_438,
    "option_02_wide_spline": 57_388,
    "option_03_sine_phase_head": 55_254,
    "option_04_shallow_sine": 52_538,
    "option_05_wide_sine": 57_828,
    "option_06_hybrid": 57_652,
    "option_07_deep_sine": 56_128,
}


def all_l2_configurations():
    return tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)), dtype=tf.float32
    )


@pytest.fixture(scope="module")
def small_models():
    return {
        option_id: ExperimentalSnakeTKANNQS(
            lattice_size=2,
            option_id=option_id,
            units=8,
            seed=101,
        )
        for option_id in OPTION_IDS
    }


def test_all_seven_h128_parameterizations_build_with_expected_counts():
    for option_id in OPTION_IDS:
        model = ExperimentalSnakeTKANNQS(
            lattice_size=2,
            option_id=option_id,
            units=128,
            seed=101,
        )
        assert model.units == 128
        assert model.parameter_count == EXPECTED_H128_PARAMETER_COUNTS[option_id]
        assert len(model.cell.branches) == 5


def test_sampler_and_wavefunction_shapes_for_every_option(small_models):
    for option_id, model in small_models.items():
        samples = model.sample(5)
        log_probability, log_psi = model.log_probsamps(samples)
        assert samples.shape == (5, 4), option_id
        assert samples.dtype == tf.float32, option_id
        assert set(np.unique(samples.numpy())).issubset({0.0, 1.0}), option_id
        assert log_probability.shape == (5,), option_id
        assert log_probability.dtype == tf.float32, option_id
        assert log_psi.shape == (5,), option_id
        assert log_psi.dtype == tf.complex64, option_id
        np.testing.assert_allclose(
            tf.math.real(log_psi),
            0.5 * log_probability,
            rtol=0.0,
            atol=0.0,
            err_msg=option_id,
        )


def test_exact_l2_probability_normalization_for_every_option(small_models):
    configurations = all_l2_configurations()
    for option_id, model in small_models.items():
        log_probability, _ = model.log_probsamps(configurations)
        np.testing.assert_allclose(
            tf.reduce_sum(tf.exp(log_probability)),
            1.0,
            rtol=1e-6,
            atol=1e-6,
            err_msg=option_id,
        )


def test_next_spin_logits_do_not_depend_on_future_suffix(small_models):
    first = tf.constant([[0, 1, 0, 1]], tf.int32)
    second = tf.constant([[0, 1, 1, 0]], tf.int32)
    prefix_length = 2

    def next_logits(model, sequence):
        previous_spin = tf.zeros((1, 2), tf.float32)
        states = model._zero_states(1)
        for index in range(prefix_length + 1):
            hidden, states = model.cell(previous_spin, states, training=False)
            if index == prefix_length:
                return model._site_logits(hidden)
            previous_spin = tf.one_hot(
                sequence[:, index], depth=2, dtype=tf.float32
            )

    for option_id, model in small_models.items():
        np.testing.assert_allclose(
            next_logits(model, first),
            next_logits(model, second),
            rtol=0.0,
            atol=0.0,
            err_msg=option_id,
        )


def test_multibranch_batch_independence_and_permutation_for_every_option(
    small_models,
):
    configurations = all_l2_configurations()
    permutation = tf.constant([7, 1, 12, 3, 15, 0, 9, 5, 10, 2, 14, 6, 11, 4, 13, 8])
    target = configurations[7:8]
    companions = tf.gather(configurations, [0, 5, 15])

    for option_id, model in small_models.items():
        target_probability, target_psi = model.log_probsamps(target)
        batch_probability, batch_psi = model.log_probsamps(
            tf.concat((target, companions), axis=0)
        )
        np.testing.assert_allclose(
            batch_probability[0], target_probability[0], atol=1e-6, err_msg=option_id
        )
        np.testing.assert_allclose(
            batch_psi[0], target_psi[0], atol=1e-6, err_msg=option_id
        )

        original_probability, original_psi = model.log_probsamps(configurations)
        permuted_probability, permuted_psi = model.log_probsamps(
            tf.gather(configurations, permutation)
        )
        inverse = tf.argsort(permutation)
        np.testing.assert_allclose(
            tf.gather(permuted_probability, inverse),
            original_probability,
            rtol=0.0,
            atol=1e-6,
            err_msg=option_id,
        )
        np.testing.assert_allclose(
            tf.gather(permuted_psi, inverse),
            original_psi,
            rtol=0.0,
            atol=1e-6,
            err_msg=option_id,
        )


def test_every_option_has_connected_finite_gradients(small_models):
    configurations = all_l2_configurations()
    weights = tf.cast(tf.range(1, 17), tf.float32)
    for option_id, model in small_models.items():
        with tf.GradientTape() as tape:
            log_probability, log_psi = model.log_probsamps(configurations)
            loss = tf.reduce_sum(weights * log_probability)
            loss += tf.reduce_sum((weights**2) * tf.math.imag(log_psi))
        gradients = tape.gradient(loss, model.trainable_variables)
        assert all(gradient is not None for gradient in gradients), option_id
        assert all(
            bool(tf.reduce_all(tf.math.is_finite(gradient))) for gradient in gradients
        ), option_id
        assert float(tf.linalg.global_norm(gradients)) > 0.0, option_id


def test_one_minimal_vmc_update_runs_for_every_option():
    for option_id in OPTION_IDS:
        model = ExperimentalSnakeTKANNQS(
            lattice_size=2,
            option_id=option_id,
            units=8,
            seed=101,
        )
        optimizer = tf.keras.optimizers.Adam(5e-4)
        hamiltonian = HeisenbergHamiltonian(2, bond_chunk=4)
        before = [variable.numpy().copy() for variable in model.trainable_variables]
        values = make_train_step(
            model,
            hamiltonian,
            optimizer,
            samples_per_step=4,
            energy_sample_chunk=2,
        )()
        assert all(bool(tf.reduce_all(tf.math.is_finite(value))) for value in values)
        assert any(
            np.any(old != variable.numpy())
            for old, variable in zip(before, model.trainable_variables)
        ), option_id
