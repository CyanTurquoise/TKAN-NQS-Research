"""Contracts for context-aware Option-5 SineKAN branches."""

import numpy as np
import tensorflow as tf

from context_branch_model import (
    ContextAwareBranchVerticalHiddenNQS,
    VerticalHiddenSnakeTKANNQS,
    build_model,
)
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
from run_experiment import (
    HeisenbergHamiltonian,
    make_train_step,
    verified_sources,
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


def test_locked_protocol_sources_and_capacity_match():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    sources = verified_sources()
    assert len(sources) == 15
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_moss"] == 44
    assert protocol["isolated_change"]["trainable_parameters_added"] == 2_560
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_added_kernel_zero_and_all_parent_variables_exact():
    parent = VerticalHiddenSnakeTKANNQS(2, 8, 101)
    variant = ContextAwareBranchVerticalHiddenNQS(2, 8, 101)
    added = variant.cell.branch_hidden_context_kernel
    assert tuple(added.shape) == (5, 8, 4)
    np.testing.assert_array_equal(
        added.numpy(), np.zeros((5, 8, 4), np.float32)
    )
    variant_common = variant.trainable_variables[1:]
    assert len(parent.trainable_variables) == len(variant_common)
    for parent_variable, variant_variable in zip(
        parent.trainable_variables, variant_common
    ):
        assert parent_variable.shape == variant_variable.shape
        np.testing.assert_allclose(
            parent_variable.numpy(),
            variant_variable.numpy(),
            rtol=0.0,
            atol=0.0,
        )


def test_initial_wavefunction_exact_and_nonzero_context_changes_only_branch_path():
    parent = VerticalHiddenSnakeTKANNQS(2, 8, 101)
    variant = ContextAwareBranchVerticalHiddenNQS(2, 8, 101)
    states = all_binary_states(4)
    parent_values = parent.log_probsamps(states)
    variant_values = variant.log_probsamps(states)
    np.testing.assert_allclose(
        parent_values[0].numpy(), variant_values[0].numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        parent_values[1].numpy(), variant_values[1].numpy(), rtol=0.0, atol=0.0
    )

    inputs = tf.constant([[0.0, 1.0]], tf.float32)
    cell_states = [
        tf.ones((1, 8), tf.float32),
        tf.ones((1, 8), tf.float32),
        *[tf.ones((1, 8), tf.float32) for _ in range(5)],
    ]
    parent_hidden, parent_new_states = parent.cell(
        inputs, cell_states, training=False
    )
    variant.cell.branch_hidden_context_kernel.assign(
        tf.ones((5, 8, 4), tf.float32)
    )
    variant_hidden, variant_new_states = variant.cell(
        inputs, cell_states, training=False
    )
    np.testing.assert_allclose(
        parent_new_states[1].numpy(),
        variant_new_states[1].numpy(),
        rtol=0.0,
        atol=0.0,
    )
    assert not np.allclose(parent_hidden.numpy(), variant_hidden.numpy())
    assert any(
        not np.allclose(parent_state.numpy(), variant_state.numpy())
        for parent_state, variant_state in zip(
            parent_new_states[2:], variant_new_states[2:]
        )
    )


def test_normalization_batch_independence_and_permutation():
    model = ContextAwareBranchVerticalHiddenNQS(2, 8, 101)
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


def test_full_batch_update_activates_new_kernel_and_large_scoring_is_finite():
    model = ContextAwareBranchVerticalHiddenNQS(2, 8, 101)
    added = model.cell.branch_hidden_context_kernel
    before = added.numpy().copy()
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert not np.array_equal(before, added.numpy())
    assert np.all(np.isfinite(added.numpy()))
    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))
