"""Contracts for causal previous-row RKAN branch substates."""

import numpy as np
import tensorflow as tf

from protocol import (
    EXPECTED_PARAMETER_COUNT,
    LATTICE_SIZE,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources
from vertical_branch_model import (
    KANCandidateCoupledNQS,
    VerticalBranchStateNQS,
    build_model,
)


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def test_locked_protocol_sources_parameters_and_cell_identity():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    sources = verified_sources()
    assert len(sources) == 14
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["isolated_change"]["trainable_parameters_added"] == 0
    assert protocol["isolated_change"]["cell_equations_modified"] is False
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT

    parent = KANCandidateCoupledNQS(2, 8, 101)
    variant = VerticalBranchStateNQS(2, 8, 101)
    assert type(parent.cell) is type(variant.cell)
    assert len(parent.trainable_variables) == len(variant.trainable_variables)
    for parent_variable, variant_variable in zip(
        parent.trainable_variables, variant.trainable_variables
    ):
        np.testing.assert_allclose(
            parent_variable.numpy(), variant_variable.numpy(), rtol=0.0, atol=0.0
        )


def test_frontier_shape_branch_order_and_merge_isolation():
    model = VerticalBranchStateNQS(3, 8, 101)
    frontier = model._zero_branch_frontier(tf.constant(3))
    assert tuple(frontier.read(0).shape) == (3, 5, 8)

    states = [
        tf.ones((1, 8), tf.float32),
        2.0 * tf.ones((1, 8), tf.float32),
        *[
            float(index + 1) * tf.ones((1, 8), tf.float32)
            for index in range(5)
        ],
    ]
    upper_hidden = 3.0 * tf.ones((1, 8), tf.float32)
    upper_branches = tf.stack(
        [
            float(10 * (index + 1)) * tf.ones((1, 8), tf.float32)
            for index in range(5)
        ],
        axis=1,
    )
    merged = model._merge_causal_states(
        states, upper_hidden, upper_branches
    )
    np.testing.assert_array_equal(merged[0].numpy(), 4.0 * np.ones((1, 8)))
    np.testing.assert_array_equal(merged[1].numpy(), states[1].numpy())
    for index, branch in enumerate(merged[2:]):
        expected = float(11 * (index + 1)) * np.ones((1, 8))
        np.testing.assert_array_equal(branch.numpy(), expected)

    doubled = model._merge_causal_states(
        states,
        states[0],
        tf.stack(states[2:], axis=1),
    )
    np.testing.assert_array_equal(doubled[0].numpy(), 2.0 * states[0].numpy())
    for chain, mixed in zip(states[2:], doubled[2:]):
        np.testing.assert_array_equal(mixed.numpy(), 2.0 * chain.numpy())


def test_first_row_zero_frontier_is_exact_parent_cell_path():
    parent = KANCandidateCoupledNQS(3, 8, 101)
    variant = VerticalBranchStateNQS(3, 8, 101)
    parent_states = parent._zero_states(1)
    variant_states = variant._zero_states(1)
    previous_spin = tf.zeros((1, 2), tf.float32)
    zero_hidden = tf.zeros((1, 8), tf.float32)
    zero_branches = tf.zeros((1, 5, 8), tf.float32)
    prescribed = [0, 1, 1]
    for spin in prescribed:
        parent_hidden, parent_states = parent.cell(
            previous_spin,
            [parent_states[0] + zero_hidden, *parent_states[1:]],
            training=False,
        )
        merged = variant._merge_causal_states(
            variant_states, zero_hidden, zero_branches
        )
        variant_hidden, variant_states = variant.cell(
            previous_spin, merged, training=False
        )
        np.testing.assert_allclose(
            parent_hidden.numpy(), variant_hidden.numpy(), rtol=0.0, atol=0.0
        )
        for parent_state, variant_state in zip(parent_states, variant_states):
            np.testing.assert_allclose(
                parent_state.numpy(), variant_state.numpy(), rtol=0.0, atol=0.0
            )
        previous_spin = tf.one_hot([spin], 2, dtype=tf.float32)


def test_normalization_batch_independence_and_permutation():
    model = VerticalBranchStateNQS(2, 8, 101)
    states = all_binary_states(4)
    logp, logpsi = model.log_probsamps(states)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(logp)).numpy(), 1.0, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        tf.math.real(logpsi).numpy(), (0.5 * logp).numpy(), atol=1e-6
    )
    singleton = model.log_probsamps(states[:1])
    np.testing.assert_allclose(logp[:1].numpy(), singleton[0].numpy(), atol=1e-6)
    np.testing.assert_allclose(logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6)
    permutation = tf.range(15, -1, -1)
    inverse = tf.argsort(permutation)
    permuted = model.log_probsamps(tf.gather(states, permutation))
    np.testing.assert_allclose(
        logp.numpy(), tf.gather(permuted[0], inverse).numpy(), atol=1e-6
    )
    np.testing.assert_allclose(
        logpsi.numpy(), tf.gather(permuted[1], inverse).numpy(), atol=1e-6
    )


def test_full_update_and_large_scoring_are_finite():
    model = VerticalBranchStateNQS(2, 8, 101)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))
