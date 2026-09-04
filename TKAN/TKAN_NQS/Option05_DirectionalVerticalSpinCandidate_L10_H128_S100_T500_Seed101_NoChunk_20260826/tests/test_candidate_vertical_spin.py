"""Contracts for a separate upper-spin map into candidate content."""

import numpy as np
import tensorflow as tf

from candidate_vertical_spin_model import (
    DirectionalVerticalSpinBranchNQS,
    DirectionalVerticalSpinCandidateNQS,
    build_model,
)
from protocol import EXPECTED_PARAMETER_COUNT, experiment_protocol
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def test_protocol_sources_capacity_and_zero_kernel():
    sources = verified_sources()
    assert len(sources) == 16
    protocol = experiment_protocol(sources)
    assert protocol["lattice_size"] == 10
    assert protocol["units"] == 128
    assert protocol["samples_per_step"] == 100
    assert protocol["steps"] == 500
    assert protocol["learning_rate"] == 5e-4
    assert protocol["seed"] == 101
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_moss"] == 342
    assert protocol["isolated_change"]["trainable_parameters_added"] == 256
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    model = build_model()
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    assert tuple(model.cell.candidate_vertical_spin_kernel.shape) == (2, 128)
    np.testing.assert_array_equal(
        model.cell.candidate_vertical_spin_kernel.numpy(),
        np.zeros((2, 128), np.float32),
    )


def test_all_winner_variables_and_initial_wavefunction_exact():
    parent = DirectionalVerticalSpinBranchNQS(2, 8, 101)
    variant = DirectionalVerticalSpinCandidateNQS(2, 8, 101)
    variant_common = [
        *variant.trainable_variables[:4],
        *variant.trainable_variables[5:],
    ]
    assert len(parent.trainable_variables) == len(variant_common)
    for parent_variable, variant_variable in zip(
        parent.trainable_variables, variant_common
    ):
        assert parent_variable.shape == variant_variable.shape
        np.testing.assert_allclose(
            parent_variable.numpy(), variant_variable.numpy(), rtol=0.0, atol=0.0
        )
    states = all_binary_states(4)
    parent_values = parent.log_probsamps(states)
    variant_values = variant.log_probsamps(states)
    np.testing.assert_allclose(
        parent_values[0].numpy(), variant_values[0].numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        parent_values[1].numpy(), variant_values[1].numpy(), rtol=0.0, atol=0.0
    )


def test_nonzero_candidate_map_changes_cell_hidden_not_branch_substates():
    parent = DirectionalVerticalSpinBranchNQS(2, 8, 101)
    variant = DirectionalVerticalSpinCandidateNQS(2, 8, 101)
    variant.cell.candidate_vertical_spin_kernel.assign(
        tf.ones((2, 8), tf.float32)
    )
    inputs = tf.constant([[1.0, 0.0]], tf.float32)
    upper = tf.constant([[0.0, 1.0]], tf.float32)
    states = [
        tf.ones((1, 8), tf.float32),
        tf.ones((1, 8), tf.float32),
        *[tf.ones((1, 8), tf.float32) for _ in range(5)],
    ]
    parent_hidden, parent_states = parent.cell(
        inputs, states, upper, training=False
    )
    variant_hidden, variant_states = variant.cell(
        inputs, states, upper, training=False
    )
    assert not np.allclose(parent_states[1].numpy(), variant_states[1].numpy())
    assert not np.allclose(parent_hidden.numpy(), variant_hidden.numpy())
    for parent_branch, variant_branch in zip(
        parent_states[2:], variant_states[2:]
    ):
        np.testing.assert_allclose(
            parent_branch.numpy(), variant_branch.numpy(), rtol=0.0, atol=0.0
        )


def test_normalization_batch_independence_and_permutation():
    model = DirectionalVerticalSpinCandidateNQS(2, 8, 101)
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


def test_full_update_activates_new_kernel_and_large_scoring_is_finite():
    model = DirectionalVerticalSpinCandidateNQS(2, 8, 101)
    kernel = model.cell.candidate_vertical_spin_kernel
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert np.any(kernel.numpy() != 0.0)
    assert np.all(np.isfinite(kernel.numpy()))
    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))
