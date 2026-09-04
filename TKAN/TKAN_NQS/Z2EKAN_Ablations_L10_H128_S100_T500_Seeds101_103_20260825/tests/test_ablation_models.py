import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf


PROJECT = Path(__file__).resolve().parents[1]
VERIFIED_PROJECT = (
    PROJECT.parent
    / (
        "EKAN_Z2_Option05_NoCh"
        "unk_L10_H128_S100_T200_Seeds101_103_20260824"
    )
)
sys.path.insert(0, str(PROJECT))

from ablation_model import AblationZ2TKANNQS  # noqa: E402


ARM_IDS = (
    "z2_1branch_dropin",
    "z2_1branch_full",
    "z2_5branch_full",
    "z2_5branch_layernorm",
    "z2_5branch_pure_basis",
    "z2_5branch_marshall",
)
FULL_ARM_IDS = ARM_IDS[1:]


def all_l2_configurations():
    return tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)), tf.float32
    )


def swap_pairs(values):
    shape = tf.shape(values)
    paired = tf.reshape(values, tf.concat((shape[:-1], (-1, 2)), axis=0))
    return tf.reshape(tf.reverse(paired, axis=(-1,)), shape)


def copy_model_weights(source, target):
    target.cell.set_weights(source.cell.get_weights())
    target.probability_head.set_weights(source.probability_head.get_weights())
    target.phase_head.set_weights(source.phase_head.get_weights())


@pytest.fixture(scope="module")
def models():
    return {
        arm_id: AblationZ2TKANNQS(
            arm_id=arm_id,
            lattice_size=2,
            units=8,
            seed=101,
        )
        for arm_id in ARM_IDS
    }


def test_public_interfaces_shapes_and_parameter_counts(models):
    expected_dimensions = {
        "z2_1branch_dropin": (1, 2, 2),
        "z2_1branch_full": (1, 2, 2),
        "z2_5branch_full": (5, 4, 8),
        "z2_5branch_layernorm": (5, 4, 8),
        "z2_5branch_pure_basis": (5, 4, 8),
        "z2_5branch_marshall": (5, 4, 8),
    }
    expected_h8_counts = {
        "z2_1branch_dropin": (372, 354),
        "z2_1branch_full": (372, 186),
        "z2_5branch_full": (2168, 1084),
        "z2_5branch_layernorm": (2208, 1104),
        "z2_5branch_pure_basis": (2168, 1084),
        "z2_5branch_marshall": (2168, 1084),
    }

    for arm_id, model in models.items():
        branch_count, input_dim, output_dim = expected_dimensions[arm_id]
        assert model.arm_id == arm_id
        assert model.branch_count == branch_count
        assert model.sub_kan_input_dim == input_dim
        assert model.sub_kan_output_dim == output_dim
        assert len(model.cell.branches) == branch_count
        assert model.cell.state_size == [8, 8] + [output_dim] * branch_count
        assert model.cell.output_size == 8
        states = model._zero_states(3)
        assert [state.shape for state in states] == [
            (3, 8),
            (3, 8),
            *[(3, output_dim)] * branch_count,
        ]
        assert model.raw_parameter_count == model.analytical_raw_parameter_count
        assert (
            model.raw_parameter_count,
            model.effective_parameter_count,
        ) == expected_h8_counts[arm_id]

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


def test_exhaustive_l2_normalization_and_causality(models):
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

    for model in models.values():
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


def test_multiple_vmc_surrogates_have_finite_gradients(models):
    configurations = all_l2_configurations()
    real = tf.linspace(-1.0, 1.0, 16)
    imaginary = tf.linspace(0.75, -0.25, 16)

    for model in models.values():
        for sign in (-1.0, 1.0):
            local_energy = tf.complex(sign * real, imaginary)
            centered = local_energy - tf.reduce_mean(local_energy)
            with tf.GradientTape() as tape:
                _, log_psi = model.log_probsamps(configurations)
                loss = 2.0 * tf.math.real(
                    tf.reduce_mean(tf.math.conj(centered) * log_psi)
                )
            gradients = tape.gradient(loss, model.trainable_variables)
            assert all(gradient is not None for gradient in gradients)
            assert all(
                bool(tf.reduce_all(tf.math.is_finite(gradient)))
                for gradient in gradients
            )
            assert float(tf.linalg.global_norm(gradients)) > 0.0


def test_every_branch_is_z2_equivariant(models):
    for model in models.values():
        inputs = tf.random.stateless_normal(
            (11, model.sub_kan_input_dim), seed=(5, 9)
        )
        for branch in model.cell.branches:
            expected = swap_pairs(branch(inputs, training=False))
            actual = branch(swap_pairs(inputs), training=False)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_global_flip_holds_for_full_arms_and_not_dropin(models):
    configurations = all_l2_configurations()
    flipped = 1.0 - configurations

    for arm_id in FULL_ARM_IDS:
        probability, log_psi = models[arm_id].log_probsamps(configurations)
        flipped_probability, flipped_log_psi = models[arm_id].log_probsamps(
            flipped
        )
        np.testing.assert_allclose(
            flipped_probability, probability, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            flipped_log_psi, log_psi, rtol=1e-5, atol=1e-5
        )
        assert models[arm_id].symmetry_scope == "full_global_spin_flip"

    dropin = models["z2_1branch_dropin"]
    probability, log_psi = dropin.log_probsamps(configurations)
    flipped_probability, flipped_log_psi = dropin.log_probsamps(flipped)
    probability_violation = tf.reduce_max(
        tf.abs(probability - flipped_probability)
    )
    phase_violation = tf.reduce_max(
        tf.abs(tf.math.imag(log_psi - flipped_log_psi))
    )
    assert float(tf.maximum(probability_violation, phase_violation)) > 1e-5
    assert dropin.symmetry_scope == "branch_only"


def test_pair_tied_layernorm_is_z2_equivariant(models):
    branch = models["z2_5branch_layernorm"].cell.branches[0]
    normalization = branch.normalization
    normalization.raw_gamma.assign(tf.constant([1.0, 3.0, 2.0, 6.0]))
    normalization.raw_beta.assign(tf.constant([-2.0, 4.0, 1.0, 7.0]))
    inputs = tf.random.stateless_normal((13, 4), seed=(17, 3))

    expected = swap_pairs(normalization(inputs))
    actual = normalization(swap_pairs(inputs))
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_pure_basis_is_equivariant_and_active_at_zero(models):
    branch = models["z2_5branch_pure_basis"].cell.branches[0]
    zero_inputs = tf.zeros((3, 4), tf.float32)
    activations = branch.layer.basis_activations(zero_inputs)
    assert activations.shape == (3, 7, 4)
    assert bool(tf.reduce_all(tf.math.is_finite(activations)))
    assert float(tf.linalg.norm(activations)) > 0.0

    inputs = tf.random.stateless_normal((9, 4), seed=(11, 21))
    expected = swap_pairs(branch(inputs, training=False))
    actual = branch(swap_pairs(inputs), training=False)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_marshall_phase_is_exact_and_preserves_l2_global_flip():
    base = AblationZ2TKANNQS(
        "z2_5branch_full", lattice_size=2, units=8, seed=103
    )
    marshall = AblationZ2TKANNQS(
        "z2_5branch_marshall", lattice_size=2, units=8, seed=103
    )
    copy_model_weights(base, marshall)
    configurations = all_l2_configurations()

    base_probability, base_log_psi = base.log_probsamps(configurations)
    marshall_probability, marshall_log_psi = marshall.log_probsamps(
        configurations
    )
    down_on_a = tf.reduce_sum(
        1
        - tf.gather(
            tf.cast(configurations, tf.int32),
            marshall.a_sublattice_indices,
            axis=1,
        ),
        axis=1,
    )
    expected_phase = np.pi * tf.cast(
        tf.math.floormod(down_on_a, 2), tf.float32
    )
    np.testing.assert_allclose(
        marshall_probability, base_probability, rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        tf.math.imag(marshall_log_psi - base_log_psi),
        expected_phase,
        rtol=1e-6,
        atol=1e-6,
    )

    flipped_probability, flipped_log_psi = marshall.log_probsamps(
        1.0 - configurations
    )
    np.testing.assert_allclose(
        flipped_probability, marshall_probability, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        flipped_log_psi, marshall_log_psi, rtol=1e-5, atol=1e-5
    )


def test_five_branch_full_arm_exactly_replays_verified_model_after_transfer():
    module_name = "verified_prior_z2_model_for_ablation_test"
    spec = importlib.util.spec_from_file_location(
        module_name, VERIFIED_PROJECT / "model.py"
    )
    verified_module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = verified_module
    spec.loader.exec_module(verified_module)

    verified = verified_module.FullyZ2EquivariantEKANTKANNQS(
        lattice_size=2, units=8, seed=107
    )
    ablation = AblationZ2TKANNQS(
        "z2_5branch_full", lattice_size=2, units=8, seed=109
    )
    copy_model_weights(verified, ablation)
    configurations = all_l2_configurations()

    verified_probability, verified_log_psi = verified.log_probsamps(
        configurations
    )
    ablation_probability, ablation_log_psi = ablation.log_probsamps(
        configurations
    )
    np.testing.assert_array_equal(ablation_probability, verified_probability)
    np.testing.assert_array_equal(ablation_log_psi, verified_log_psi)
