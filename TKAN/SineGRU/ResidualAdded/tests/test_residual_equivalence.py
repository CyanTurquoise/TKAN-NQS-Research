import itertools

import numpy as np
import tensorflow as tf

from SineGRU import PeriodicSineGRUNQS
from SineGRU.ResidualAdded import PeriodicResidualAddedSineGRUNQS


def test_zero_initialized_residual_exactly_matches_parent_at_step_zero():
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    parent = PeriodicSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=181,
    )
    residual = PeriodicResidualAddedSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=181,
    )
    parent_log_probabilities, parent_log_amplitudes = parent.log_probsamps(
        configurations,
        symmetrize=False,
        parity=False,
    )
    residual_log_probabilities, residual_log_amplitudes = residual.log_probsamps(
        configurations,
        symmetrize=False,
        parity=False,
    )
    np.testing.assert_array_equal(
        residual_log_probabilities,
        parent_log_probabilities,
    )
    np.testing.assert_array_equal(
        residual_log_amplitudes,
        parent_log_amplitudes,
    )


def test_residual_kernels_receive_nonzero_gradients():
    model = PeriodicResidualAddedSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=191,
    )
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    weights = tf.range(1, 17, dtype=tf.float32)
    with tf.GradientTape() as tape:
        log_probabilities, log_amplitudes = model.log_probsamps(
            configurations,
            symmetrize=False,
            parity=False,
        )
        loss = tf.reduce_sum(weights * log_probabilities)
        loss += tf.reduce_sum(weights * tf.math.imag(log_amplitudes))
    gradients = tape.gradient(
        loss,
        (
            model.cell.candidate_affine_spin_kernel,
            model.cell.update_affine_spin_kernel,
        ),
    )
    assert all(gradient is not None for gradient in gradients)
    assert all(bool(tf.reduce_all(tf.math.is_finite(gradient))) for gradient in gradients)
    assert all(float(tf.linalg.global_norm([gradient])) > 0.0 for gradient in gradients)
