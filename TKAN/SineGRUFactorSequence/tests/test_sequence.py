import itertools

import numpy as np
import tensorflow as tf

from SineGRU import PeriodicSineGRUNQS
from SineGRUFactorSequence import (
    AFFINE_NO_Q,
    CANDIDATE_KAN_NO_Q,
    CANDIDATE_KAN_Q,
    PeriodicFactorSequenceNQS,
)


EXPECTED_COUNTS = {
    AFFINE_NO_Q: 50_564,
    CANDIDATE_KAN_NO_Q: 54_252,
    CANDIDATE_KAN_Q: 54_492,
}


def make(arm, seed=101):
    return PeriodicFactorSequenceNQS(
        2,
        arm=arm,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
    )


def assert_equal_variables(left, right):
    np.testing.assert_array_equal(left.numpy(), right.numpy())


def test_locked_counts_and_state_topology():
    for arm, expected in EXPECTED_COUNTS.items():
        model = make(arm)
        assert model.parameter_count == expected
        states = model.cell.initial_branch_states(3)
        assert len(states) == (5 if arm == CANDIDATE_KAN_Q else 0)
        assert [tuple(state.shape) for state in states] == [(3, 8)] * len(states)


def test_adjacent_arms_share_exact_overlapping_initialization():
    affine = make(AFFINE_NO_Q)
    no_q = make(CANDIDATE_KAN_NO_Q)
    with_q = make(CANDIDATE_KAN_Q)
    parent = PeriodicSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=101,
    )
    models = (affine, no_q, with_q, parent)
    for model in models[1:]:
        for name in (
            "candidate_hidden_kernel",
            "update_hidden_kernel",
            "candidate_bias",
            "update_bias",
            "merge_kernel",
        ):
            assert_equal_variables(getattr(affine.cell, name), getattr(model.cell, name))
        assert_equal_variables(affine.readout.kernel, model.readout.kernel)
        assert_equal_variables(affine.readout.bias, model.readout.bias)
        assert_equal_variables(affine.dense_phase.kernel, model.dense_phase.kernel)
        assert_equal_variables(affine.dense_phase.bias, model.dense_phase.bias)
    assert_equal_variables(no_q.cell.branch_spin_kernel, with_q.cell.branch_spin_kernel)
    assert_equal_variables(no_q.cell.candidate_spin_weight, with_q.cell.candidate_spin_weight)
    assert_equal_variables(with_q.cell.branch_state_kernel, parent.cell.branch_state_kernel)
    assert_equal_variables(
        with_q.cell.branch_state_coefficients,
        parent.cell.branch_state_coefficients,
    )
    for no_q_branch, q_branch, parent_branch in zip(
        no_q.cell.branches, with_q.cell.branches, parent.cell.branches
    ):
        for left, middle, right in zip(
            no_q_branch.variables,
            q_branch.variables,
            parent_branch.variables,
        ):
            assert_equal_variables(left, middle)
            assert_equal_variables(middle, right)


def test_q_addition_does_not_change_first_site_logits_at_zero_state():
    no_q = make(CANDIDATE_KAN_NO_Q)
    with_q = make(CANDIDATE_KAN_Q)
    configurations = tf.constant([[0, 1, 1, 0], [1, 0, 0, 1]], tf.float32)
    no_q_logits = tf.gather(no_q(configurations), no_q.scan_indices, axis=1)
    q_logits = tf.gather(with_q(configurations), with_q.scan_indices, axis=1)
    np.testing.assert_allclose(no_q_logits[:, 0], q_logits[:, 0], rtol=0.0, atol=0.0)


def test_batch_independence_causality_and_exact_normalization():
    all_configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    for arm in EXPECTED_COUNTS:
        model = make(arm, seed=113)
        target = all_configurations[3:4]
        alone = model(target)
        batched = model(tf.concat((target, all_configurations[:3]), axis=0))
        np.testing.assert_allclose(alone[0], batched[0], rtol=0.0, atol=1e-6)
        log_probabilities, log_amplitudes = model.log_probsamps(
            all_configurations,
            symmetrize=False,
            parity=False,
        )
        np.testing.assert_allclose(
            tf.reduce_sum(tf.exp(log_probabilities)),
            1.0,
            rtol=1e-6,
            atol=1e-6,
        )
        assert bool(tf.reduce_all(tf.math.is_finite(log_probabilities)))
        assert bool(tf.reduce_all(tf.math.is_finite(tf.math.real(log_amplitudes))))
        assert bool(tf.reduce_all(tf.math.is_finite(tf.math.imag(log_amplitudes))))
        first = np.zeros((4,), np.float32)
        second = first.copy()
        second[model.scan_indices.numpy()[2:]] = 1.0
        logits = tf.gather(
            model(tf.constant(np.stack((first, second)))),
            model.scan_indices,
            axis=1,
        )
        np.testing.assert_allclose(logits[0, :3], logits[1, :3], rtol=0.0, atol=1e-6)


def test_each_active_parameter_has_a_finite_nonzero_gradient():
    configurations = tf.constant(
        [[0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1]],
        tf.float32,
    )
    probability_weights = tf.constant((1.0, 2.0, 3.0), tf.float32)
    phase_weights = tf.constant((3.0, 2.0, 1.0), tf.float32)
    for arm in EXPECTED_COUNTS:
        model = make(arm, seed=127)
        with tf.GradientTape() as tape:
            log_probabilities, log_amplitudes = model.log_probsamps(
                configurations,
                symmetrize=False,
                parity=False,
            )
            loss = tf.reduce_sum(log_probabilities * probability_weights)
            loss += tf.reduce_sum(tf.math.imag(log_amplitudes) * phase_weights)
        gradients = tape.gradient(loss, model.trainable_variables)
        assert all(gradient is not None for gradient in gradients)
        assert all(bool(tf.reduce_all(tf.math.is_finite(g))) for g in gradients)
        assert all(float(tf.linalg.global_norm([g])) > 0.0 for g in gradients)
