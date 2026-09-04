import itertools

import keras
import numpy as np
import tensorflow as tf

from SineGRU import PeriodicSineGRUNQS
from SineGRU.nqs import PeriodicSineGRUNQS as ParentNQS
from SineGRUMLP import (
    MLP_HIDDEN_UNITS,
    PeriodicMLPGRUNQS,
    branch_initialization_record,
    pair_shared_initialization,
)


def make_pair(seed=101, lattice_size=2):
    keras.utils.set_random_seed(seed)
    parent = PeriodicSineGRUNQS(
        lattice_size,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
    )
    keras.utils.set_random_seed(seed)
    mlp = PeriodicMLPGRUNQS(
        lattice_size,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
    )
    return parent, mlp


def test_exact_trainable_parameter_match_and_mlp_shapes():
    _, model = make_pair()
    assert MLP_HIDDEN_UNITS == 24
    assert model.parameter_count == 56_540
    assert len(model.cell.branches) == 5
    for branch in model.cell.branches:
        assert branch.hidden.kernel.shape == (4, 24)
        assert branch.hidden.bias is None
        assert branch.output_layer.kernel.shape == (24, 8)
        assert branch.output_layer.bias.shape == (8,)
        assert sum(
            int(np.prod(variable.shape)) for variable in branch.trainable_variables
        ) == 296
    assert len(model.non_trainable_variables) == 0


def test_shared_initialization_is_bitwise_paired():
    parent, model = make_pair(seed=103)
    record = pair_shared_initialization(model, parent)
    assert len(record) == 14
    assert all(values["max_abs_error"] == 0.0 for values in record.values())
    assert all(
        values["mlp_sha256"] == values["sinegru_sha256"]
        for values in record.values()
    )


def test_branch_contract_and_parameter_record():
    parent, model = make_pair(seed=107)
    record = branch_initialization_record(model, parent)
    assert record["probe_shape"] == [16, 4]
    assert record["mlp_output_shape"] == [16, 5, 8]
    assert record["sinekan_output_shape"] == [16, 5, 8]
    assert record["mlp_trainable_parameters_per_branch"] == [296] * 5
    assert record["sinekan_trainable_parameters_per_branch"] == [296] * 5


def test_nqs_sampling_and_scoring_methods_are_inherited_unchanged():
    assert PeriodicMLPGRUNQS.sample is ParentNQS.sample
    assert PeriodicMLPGRUNQS._raw_log_probsamps is ParentNQS._raw_log_probsamps
    assert PeriodicMLPGRUNQS.log_probsamps is ParentNQS.log_probsamps


def test_cell_and_nqs_interfaces():
    _, model = make_pair(seed=109, lattice_size=3)
    batch_size = 3
    spin_inputs = tuple(tf.zeros((batch_size, 2), tf.float32) for _ in range(4))
    hidden_states = tuple(tf.zeros((batch_size, 64), tf.float32) for _ in range(4))
    branch_states = model.cell.initial_branch_states(batch_size)
    hidden, new_states = model.cell(
        spin_inputs,
        hidden_states,
        branch_states,
        training=False,
    )
    branch_context, direct_states = model.cell.branch_forward(
        tf.concat(spin_inputs, axis=1),
        branch_states,
        training=False,
    )
    assert hidden.shape == (batch_size, 64)
    assert branch_context.shape == (batch_size, 40)
    assert [tuple(state.shape) for state in new_states] == [(batch_size, 8)] * 5
    assert [tuple(state.shape) for state in direct_states] == [(batch_size, 8)] * 5
    samples = model.sample(16)
    logp, logpsi = model.log_probsamps(samples, symmetrize=False, parity=False)
    assert samples.shape == (16, 9)
    assert logp.shape == (16,)
    assert logpsi.shape == (16,)
    assert bool(tf.reduce_all(tf.math.is_finite(logp)))
    assert bool(tf.reduce_all(tf.math.is_finite(tf.math.real(logpsi))))
    assert bool(tf.reduce_all(tf.math.is_finite(tf.math.imag(logpsi))))


def test_exact_l2_probability_normalization():
    _, model = make_pair(seed=113)
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    logp, _ = model.log_probsamps(
        configurations,
        symmetrize=False,
        parity=False,
    )
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(logp)),
        1.0,
        rtol=1e-6,
        atol=1e-6,
    )


def test_logits_respect_snake_prefix_boundary():
    _, model = make_pair(seed=127, lattice_size=3)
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


def test_every_mlp_parameter_has_finite_nonzero_gradient():
    _, model = make_pair(seed=131, lattice_size=3)
    configurations = tf.constant(
        [
            [0, 1, 0, 1, 1, 0, 1, 0, 1],
            [1, 0, 1, 0, 0, 1, 0, 1, 0],
        ],
        tf.float32,
    )
    weights = tf.reshape(tf.range(1, 37, dtype=tf.float32), (2, 9, 2))
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(model(configurations) * weights)
    gradients = tape.gradient(loss, model.trainable_variables)
    mlp_paths = [
        variable.path
        for branch in model.cell.branches
        for variable in branch.trainable_variables
    ]
    gradient_by_path = dict(
        zip((variable.path for variable in model.trainable_variables), gradients)
    )
    assert all(gradient_by_path[path] is not None for path in mlp_paths)
    assert all(
        bool(tf.reduce_all(tf.math.is_finite(gradient_by_path[path])))
        for path in mlp_paths
    )
    assert all(
        float(tf.linalg.global_norm([gradient_by_path[path]])) > 0.0
        for path in mlp_paths
    )
