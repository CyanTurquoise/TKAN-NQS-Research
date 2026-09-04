import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from model import (  # noqa: E402
    DropInZ2EKANTKANNQS,
    FullyZ2EquivariantEKANTKANNQS,
)


def all_l2_configurations():
    return tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)), tf.float32
    )


def swap_pairs(values):
    shape = tf.shape(values)
    paired = tf.reshape(values, tf.concat((shape[:-1], (-1, 2)), axis=0))
    return tf.reshape(tf.reverse(paired, axis=(-1,)), shape)


@pytest.fixture(scope="module")
def models():
    return (
        DropInZ2EKANTKANNQS(lattice_size=2, units=8, seed=101),
        FullyZ2EquivariantEKANTKANNQS(
            lattice_size=2, units=8, seed=101
        ),
    )


def test_option5_shapes_and_recurrent_state_metadata(models):
    for model in models:
        assert model.sub_kan_input_dim == 4
        assert model.sub_kan_output_dim == 8
        assert len(model.cell.branches) == 5
        assert model.cell.state_size == [8, 8, 8, 8, 8, 8, 8]
        assert model.cell.output_size == 8
        states = model._zero_states(3)
        assert [state.shape for state in states] == [
            (3, 8),
            (3, 8),
            (3, 8),
            (3, 8),
            (3, 8),
            (3, 8),
            (3, 8),
        ]

        samples = model.sample(5)
        log_probability, log_psi = model.log_probsamps(samples)
        assert samples.shape == (5, 4)
        assert samples.dtype == tf.float32
        assert set(np.unique(samples.numpy())).issubset({0.0, 1.0})
        assert log_probability.shape == (5,)
        assert log_probability.dtype == tf.float32
        assert log_psi.shape == (5,)
        assert log_psi.dtype == tf.complex64
        np.testing.assert_allclose(
            tf.math.real(log_psi), 0.5 * log_probability, atol=0.0
        )


def test_default_hidden_width_is_h128():
    drop_in = DropInZ2EKANTKANNQS(lattice_size=1, seed=101)
    fully_equivariant = FullyZ2EquivariantEKANTKANNQS(
        lattice_size=1, seed=101
    )
    assert drop_in.units == 128
    assert drop_in.cell.state_size[:2] == [128, 128]
    assert len(drop_in.cell.branches) == 5
    assert drop_in.parameter_count == 57_608
    assert fully_equivariant.parameter_count == 57_608
    assert drop_in.effective_parameter_count == 56_978
    assert fully_equivariant.effective_parameter_count == 28_804


def test_multibranch_batch_independence_and_permutation(models):
    configurations = all_l2_configurations()
    target = configurations[7:8]
    companions = tf.gather(configurations, [0, 5, 15])
    permutation = tf.constant(
        [7, 1, 12, 3, 15, 0, 9, 5, 10, 2, 14, 6, 11, 4, 13, 8]
    )

    for model in models:
        target_probability, target_psi = model.log_probsamps(target)
        batch_probability, batch_psi = model.log_probsamps(
            tf.concat((target, companions), axis=0)
        )
        np.testing.assert_allclose(
            batch_probability[0], target_probability[0], atol=1e-6
        )
        np.testing.assert_allclose(batch_psi[0], target_psi[0], atol=1e-6)

        original_probability, original_psi = model.log_probsamps(
            configurations
        )
        permuted_probability, permuted_psi = model.log_probsamps(
            tf.gather(configurations, permutation)
        )
        inverse = tf.argsort(permutation)
        np.testing.assert_allclose(
            tf.gather(permuted_probability, inverse),
            original_probability,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            tf.gather(permuted_psi, inverse), original_psi, atol=1e-6
        )


def test_exhaustive_l2_normalization_and_autoregressive_causality(models):
    configurations = all_l2_configurations()
    first = tf.constant([[0, 1, 0, 1]], tf.int32)
    second = tf.constant([[0, 1, 1, 0]], tf.int32)

    def logits_after_two_spin_prefix(model, sequence):
        previous_spin = tf.zeros((1, 2), tf.float32)
        states = model._zero_states(1)
        for index in range(3):
            hidden, states = model.cell(
                previous_spin, states, training=False
            )
            if index == 2:
                return model._site_logits(hidden)
            previous_spin = tf.one_hot(
                sequence[:, index], 2, dtype=tf.float32
            )

    for model in models:
        log_probability, _ = model.log_probsamps(configurations)
        np.testing.assert_allclose(
            tf.reduce_sum(tf.exp(log_probability)),
            1.0,
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            logits_after_two_spin_prefix(model, first),
            logits_after_two_spin_prefix(model, second),
            rtol=0.0,
            atol=0.0,
        )


def test_all_trainable_variables_receive_finite_gradients(models):
    configurations = all_l2_configurations()
    weights = tf.cast(tf.range(1, 17), tf.float32)
    for model in models:
        with tf.GradientTape() as tape:
            log_probability, log_psi = model.log_probsamps(configurations)
            loss = tf.reduce_sum(weights * log_probability)
            loss += tf.reduce_sum((weights**2) * tf.math.imag(log_psi))
        gradients = tape.gradient(loss, model.trainable_variables)
        assert all(gradient is not None for gradient in gradients)
        assert all(
            bool(tf.reduce_all(tf.math.is_finite(gradient)))
            for gradient in gradients
        )
        assert float(tf.linalg.global_norm(gradients)) > 0.0


def test_each_ekan_branch_is_z2_equivariant(models):
    branch_inputs = tf.random.stateless_normal((11, 4), seed=(5, 9))
    for model in models:
        for branch in model.cell.branches:
            expected = swap_pairs(branch(branch_inputs, training=False))
            actual = branch(swap_pairs(branch_inputs), training=False)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_only_fully_constrained_model_has_global_spin_flip_invariance(models):
    drop_in, fully_equivariant = models
    configurations = all_l2_configurations()
    flipped = 1.0 - configurations

    probability, log_psi = fully_equivariant.log_probsamps(configurations)
    flipped_probability, flipped_log_psi = fully_equivariant.log_probsamps(
        flipped
    )
    np.testing.assert_allclose(
        flipped_probability, probability, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        flipped_log_psi, log_psi, rtol=1e-5, atol=1e-5
    )
    assert fully_equivariant.symmetry_scope == "full_global_spin_flip"

    drop_probability, drop_log_psi = drop_in.log_probsamps(configurations)
    flipped_drop_probability, flipped_drop_log_psi = drop_in.log_probsamps(
        flipped
    )
    probability_violation = tf.reduce_max(
        tf.abs(drop_probability - flipped_drop_probability)
    )
    phase_violation = tf.reduce_max(
        tf.abs(tf.math.imag(drop_log_psi - flipped_drop_log_psi))
    )
    assert float(tf.maximum(probability_violation, phase_violation)) > 1e-5
    assert drop_in.symmetry_scope == "branch_only"


def test_grid_update_replays_all_branch_inputs(monkeypatch):
    model = DropInZ2EKANTKANNQS(lattice_size=2, units=8, seed=103)
    samples = all_l2_configurations()[:3]
    captured = []

    for branch in model.cell.branches:
        monkeypatch.setattr(
            branch,
            "update_grid_from_samples",
            lambda values, captured=captured: captured.append(values),
        )

    model.update_grids_from_samples(samples)
    assert len(captured) == 5
    for values in captured:
        assert values.shape == (3 * model.num_spins, 4)
        assert bool(tf.reduce_all(tf.math.is_finite(values)))


def test_grid_update_preserves_supplied_wavefunction_and_full_z2_symmetry():
    model = FullyZ2EquivariantEKANTKANNQS(
        lattice_size=2, units=8, seed=103
    )
    configurations = all_l2_configurations()
    before_probability, before_log_psi = model.log_probsamps(configurations)

    model.update_grids_from_samples(configurations)

    after_probability, after_log_psi = model.log_probsamps(configurations)
    flipped_probability, flipped_log_psi = model.log_probsamps(
        1.0 - configurations
    )
    np.testing.assert_allclose(
        after_probability, before_probability, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        after_log_psi, before_log_psi, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        flipped_probability, after_probability, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        flipped_log_psi, after_log_psi, rtol=1e-5, atol=1e-5
    )
