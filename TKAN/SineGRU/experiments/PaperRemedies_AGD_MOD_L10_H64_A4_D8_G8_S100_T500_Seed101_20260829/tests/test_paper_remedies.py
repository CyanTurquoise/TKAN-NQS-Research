import inspect
import itertools

import numpy as np
import tensorflow as tf

from SineGRU import PeriodicSineGRUNQS
from modulus_nqs import ModulusPeriodicSineGRUNQS
from physics import BarePeriodicHeisenbergHamiltonian
from protocol import (
    AGD_DECAY_STEPS,
    AGD_INITIAL_TEMPERATURE,
    EXPECTED_PARAMETER_COUNT,
    LATTICE_SIZE,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    experiment_protocol,
)
from train import (
    agd_temperature,
    agd_weights,
    make_agd_train_step,
    make_standard_train_step,
    unique_rows_with_counts,
)


def test_locked_protocols_are_matched_except_for_the_paper_remedy():
    protocols = {
        variant: experiment_protocol(
            variant,
            LATTICE_SIZE,
            TRAIN_SAMPLES,
            STEPS,
            LEARNING_RATE,
            SEED,
            AGD_INITIAL_TEMPERATURE,
            AGD_DECAY_STEPS,
            {},
        )
        for variant in ("agd", "modulus")
    }
    for protocol in protocols.values():
        assert protocol["lattice_size"] == 10
        assert protocol["samples_per_step"] == 100
        assert protocol["steps"] == 500
        assert protocol["learning_rate"] == 5e-4
        assert protocol["seed"] == 101
        assert protocol["parameter_count"] == 56_540
        assert protocol["use_complex"] is True
        assert protocol["apply_marshall_sign"] is False
        assert protocol["h_symmetries_u1"] is False
        assert protocol["l_symmetries_c4v"] is False
        assert protocol["spin_parity"] is False
        assert protocol["gradient_clip"] is None
        assert protocol["probability_clipping"] is False
        assert protocol["automatic_nan_repair"] is False
        assert protocol["connected_configurations_per_step"] == 20_000
    assert protocols["agd"]["adaptation"]["initial_temperature"] == 6.0
    assert protocols["agd"]["adaptation"]["temperature_decay_steps"] == 50
    assert protocols["modulus"]["adaptation"]["denominator_epsilon"] is None


def test_square_modulus_rule_and_scale_invariance():
    model = ModulusPeriodicSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=181,
    )
    raw = tf.constant(((1.0, 2.0), (-3.0, 4.0)), tf.float32)
    expected = np.asarray(((0.2, 0.8), (0.36, 0.64)), np.float32)
    probabilities = model.modulus_probabilities(raw)
    np.testing.assert_allclose(probabilities, expected, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(
        tf.reduce_sum(probabilities, axis=1),
        np.ones((2,), np.float32),
        rtol=0.0,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        model.modulus_probabilities(37.0 * raw),
        probabilities,
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        model.modulus_probabilities(-3.0 * raw),
        probabilities,
        rtol=1e-6,
        atol=1e-7,
    )
    assert bool(
        tf.reduce_all(
            tf.math.is_nan(
                model.modulus_probabilities(tf.zeros((1, 2), tf.float32))
            )
        )
    )


def test_modulus_nqs_normalization_causality_and_unchanged_heads():
    base = PeriodicSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=191,
    )
    model = ModulusPeriodicSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=191,
    )
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    np.testing.assert_allclose(model.dense.kernel, base.dense.kernel)
    np.testing.assert_allclose(model.dense.bias, base.dense.bias)
    np.testing.assert_allclose(model.dense_phase.kernel, base.dense_phase.kernel)
    np.testing.assert_allclose(model.dense_phase.bias, base.dense_phase.bias)
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    log_probabilities, log_amplitudes = model.log_probsamps(
        configurations,
        symmetrize=False,
        parity=False,
    )
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(log_probabilities)),
        1.0,
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        tf.math.real(log_amplitudes),
        0.5 * log_probabilities,
        rtol=0.0,
        atol=0.0,
    )
    first = np.zeros((4,), np.float32)
    second = first.copy()
    changed_snake_position = 2
    second[model.scan_indices.numpy()[changed_snake_position:]] = 1.0
    raw_outputs = model(tf.constant(np.stack((first, second))))
    probabilities = model.modulus_probabilities(raw_outputs)
    snake_probabilities = tf.gather(probabilities, model.scan_indices, axis=1)
    np.testing.assert_allclose(
        snake_probabilities[0, : changed_snake_position + 1],
        snake_probabilities[1, : changed_snake_position + 1],
        rtol=0.0,
        atol=1e-6,
    )


def test_agd_temperature_unique_support_and_weights():
    assert float(agd_temperature(0, 6.0, 50)) == 6.0
    assert float(agd_temperature(25, 6.0, 50)) == 3.5
    assert float(agd_temperature(50, 6.0, 50)) == 1.0
    assert float(agd_temperature(500, 6.0, 50)) == 1.0
    samples = tf.constant(
        ((0.0, 1.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)),
        tf.float32,
    )
    unique, inverse, counts, first_indices = unique_rows_with_counts(samples)
    np.testing.assert_allclose(
        unique,
        np.asarray(((0.0, 1.0), (1.0, 0.0), (1.0, 1.0))),
    )
    np.testing.assert_array_equal(inverse, (0, 0, 1, 2))
    np.testing.assert_array_equal(counts, (2, 1, 1))
    np.testing.assert_array_equal(first_indices, (0, 2, 3))
    log_probabilities = tf.math.log(tf.constant((0.64, 0.16, 0.04)))
    weights = agd_weights(log_probabilities, 2.0)
    expected = np.sqrt((0.64, 0.16, 0.04))
    expected /= np.sum(expected)
    np.testing.assert_allclose(weights, expected, rtol=1e-6, atol=1e-7)


def test_one_update_for_each_paper_remedy():
    tf.keras.utils.set_random_seed(197)
    agd_model = PeriodicSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=197,
    )
    hamiltonian = BarePeriodicHeisenbergHamiltonian(2)
    agd_optimizer = tf.keras.optimizers.Adam(5e-4)
    before_agd = [variable.numpy().copy() for variable in agd_model.trainable_variables]
    agd_outputs = make_agd_train_step(
        agd_model,
        hamiltonian,
        agd_optimizer,
        4,
        6.0,
        50,
    )(tf.constant(0, tf.int32))
    assert all(
        bool(tf.reduce_all(tf.math.is_finite(tf.cast(output, tf.float32))))
        for output in agd_outputs
    )
    assert any(
        np.any(before != variable.numpy())
        for before, variable in zip(before_agd, agd_model.trainable_variables)
    )
    tf.keras.utils.set_random_seed(199)
    modulus_model = ModulusPeriodicSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=199,
    )
    modulus_optimizer = tf.keras.optimizers.Adam(5e-4)
    before_modulus = [
        variable.numpy().copy() for variable in modulus_model.trainable_variables
    ]
    modulus_outputs = make_standard_train_step(
        modulus_model,
        hamiltonian,
        modulus_optimizer,
        4,
    )(tf.constant(0, tf.int32))
    assert all(
        bool(tf.reduce_all(tf.math.is_finite(tf.cast(output, tf.float32))))
        for output in modulus_outputs
    )
    assert any(
        np.any(before != variable.numpy())
        for before, variable in zip(
            before_modulus,
            modulus_model.trainable_variables,
        )
    )


def test_no_defensive_probability_or_gradient_operations():
    modulus_source = inspect.getsource(ModulusPeriodicSineGRUNQS)
    train_source = inspect.getsource(make_agd_train_step) + inspect.getsource(
        make_standard_train_step
    )
    assert "clip_by_value" not in modulus_source
    assert "nan_to_num" not in modulus_source
    assert "epsilon" not in modulus_source
    assert "clip_by_value" not in train_source
