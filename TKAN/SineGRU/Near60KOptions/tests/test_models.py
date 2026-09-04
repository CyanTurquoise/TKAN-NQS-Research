import itertools

import numpy as np
import pytest
import tensorflow as tf

from SineGRU.Near60KOptions.BranchD12 import PeriodicBranchD12SineGRUNQS
from SineGRU.Near60KOptions.HiddenH66 import PeriodicHiddenH66SineGRUNQS


VARIANTS = (
    (PeriodicBranchD12SineGRUNQS, 64, 12, 59_880),
    (PeriodicHiddenH66SineGRUNQS, 66, 8, 59_832),
)


@pytest.mark.parametrize("model_class,hidden,branch_width,parameters", VARIANTS)
def test_locked_shapes_and_parameter_counts(
    model_class,
    hidden,
    branch_width,
    parameters,
):
    model = model_class(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=211,
    )
    assert model.cell.units == hidden
    assert model.cell.branch_output_dim == branch_width
    assert model.cell.branch_state_kernel.shape == (5, branch_width, 4)
    assert model.cell.branch_state_coefficients.shape == (5, 2 * branch_width)
    assert model.cell.candidate_spin_weight.shape == (5 * branch_width, hidden)
    assert model.cell.update_spin_weight.shape == (5 * branch_width, hidden)
    assert model.cell.candidate_hidden_kernel.shape == (4 * hidden, hidden)
    assert model.cell.update_hidden_kernel.shape == (4 * hidden, hidden)
    assert model.cell.merge_kernel.shape == (4 * hidden, hidden)
    assert model.dense.kernel.shape == (hidden, 2)
    assert model.dense_phase.kernel.shape == (hidden, 2)
    assert model.parameter_count == parameters
    assert sum(int(np.prod(v.shape)) for v in model.non_trainable_variables) == 160


@pytest.mark.parametrize("model_class,hidden,branch_width,parameters", VARIANTS)
def test_sample_score_and_exact_probability_normalization(
    model_class,
    hidden,
    branch_width,
    parameters,
):
    model = model_class(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=223,
    )
    samples = model.sample(16)
    log_probabilities, log_amplitudes = model.log_probsamps(
        samples,
        symmetrize=False,
        parity=False,
    )
    assert samples.shape == (16, 4)
    assert log_probabilities.shape == (16,)
    assert log_amplitudes.shape == (16,)
    assert bool(tf.reduce_all(tf.math.is_finite(log_probabilities)))
    assert bool(tf.reduce_all(tf.math.is_finite(tf.math.real(log_amplitudes))))
    assert bool(tf.reduce_all(tf.math.is_finite(tf.math.imag(log_amplitudes))))
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    exact_log_probabilities, _ = model.log_probsamps(
        configurations,
        symmetrize=False,
        parity=False,
    )
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(exact_log_probabilities)),
        1.0,
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("model_class,hidden,branch_width,parameters", VARIANTS)
def test_snake_prefix_causality_and_batch_independence(
    model_class,
    hidden,
    branch_width,
    parameters,
):
    model = model_class(
        3,
        use_complex=True,
        h_symmetries=False,
        seed=227,
    )
    first = np.zeros((9,), np.float32)
    second = first.copy()
    changed_snake_position = 4
    second[model.scan_indices.numpy()[changed_snake_position:]] = 1.0
    logits = model(tf.constant(np.stack((first, second))))
    snake_logits = tf.gather(logits, model.scan_indices, axis=1)
    np.testing.assert_allclose(
        snake_logits[0, : changed_snake_position + 1],
        snake_logits[1, : changed_snake_position + 1],
        rtol=0.0,
        atol=1e-6,
    )
    target = tf.constant([[0, 1, 1, 0, 1, 0, 0, 1, 0]], tf.float32)
    companions = tf.constant(
        [[1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0]],
        tf.float32,
    )
    alone = model(target)
    batched = model(tf.concat((target, companions), axis=0))
    np.testing.assert_allclose(alone[0], batched[0], rtol=0.0, atol=1e-6)


def test_parameter_count_is_lattice_size_independent():
    for model_class, _, _, parameters in VARIANTS:
        small = model_class(2, use_complex=True, h_symmetries=False, seed=229)
        larger = model_class(4, use_complex=True, h_symmetries=False, seed=229)
        assert small.parameter_count == parameters
        assert larger.parameter_count == parameters
