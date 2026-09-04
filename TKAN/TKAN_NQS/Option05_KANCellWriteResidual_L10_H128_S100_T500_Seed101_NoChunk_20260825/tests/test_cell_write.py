"""Contracts for the signed KAN cell-write residual."""

import numpy as np
import tensorflow as tf

from cell_write_model import (
    KANCellWriteResidualNQS,
    KANCandidateCoupledNQS,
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


def test_locked_protocol_sources_and_capacity():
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
    assert protocol["parameter_difference_vs_moss"] == 46
    assert (
        protocol["isolated_change"]["trainable_parameters_added_vs_scalar_winner"]
        == 1
    )
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_beta_zero_all_scalar_winner_variables_and_wavefunction_exact():
    winner = KANCandidateCoupledNQS(2, 8, 101)
    variant = KANCellWriteResidualNQS(2, 8, 101)
    assert tuple(variant.cell.candidate_kan_scale.shape) == ()
    assert float(variant.cell.candidate_kan_scale.numpy()) == 0.0
    assert tuple(variant.cell.kan_cell_write_scale.shape) == ()
    assert float(variant.cell.kan_cell_write_scale.numpy()) == 0.0

    variant_without_beta = [
        variant.trainable_variables[0],
        variant.trainable_variables[1],
        *variant.trainable_variables[3:],
    ]
    assert len(winner.trainable_variables) == len(variant_without_beta)
    for winner_variable, variant_variable in zip(
        winner.trainable_variables, variant_without_beta
    ):
        assert winner_variable.shape == variant_variable.shape
        np.testing.assert_allclose(
            winner_variable.numpy(),
            variant_variable.numpy(),
            rtol=0.0,
            atol=0.0,
        )

    states = all_binary_states(4)
    winner_values = winner.log_probsamps(states)
    variant_values = variant.log_probsamps(states)
    np.testing.assert_allclose(
        winner_values[0].numpy(), variant_values[0].numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        winner_values[1].numpy(), variant_values[1].numpy(), rtol=0.0, atol=0.0
    )


def test_nonzero_beta_changes_cell_hidden_but_not_branch_states():
    winner = KANCandidateCoupledNQS(2, 8, 101)
    variant = KANCellWriteResidualNQS(2, 8, 101)
    inputs = tf.constant([[0.0, 1.0]], tf.float32)
    states = [
        tf.ones((1, 8), tf.float32),
        tf.ones((1, 8), tf.float32),
        *[tf.ones((1, 8), tf.float32) for _ in range(5)],
    ]
    winner.cell.candidate_kan_scale.assign(0.25)
    variant.cell.candidate_kan_scale.assign(0.25)
    variant.cell.kan_cell_write_scale.assign(1.0)
    winner_hidden, winner_states = winner.cell(inputs, states, training=False)
    variant_hidden, variant_states = variant.cell(inputs, states, training=False)
    assert not np.allclose(winner_states[1].numpy(), variant_states[1].numpy())
    assert not np.allclose(winner_hidden.numpy(), variant_hidden.numpy())
    for winner_branch, variant_branch in zip(
        winner_states[2:], variant_states[2:]
    ):
        np.testing.assert_allclose(
            winner_branch.numpy(), variant_branch.numpy(), rtol=0.0, atol=0.0
        )


def test_normalization_batch_independence_and_permutation():
    model = KANCellWriteResidualNQS(2, 8, 101)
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


def test_full_update_learns_beta_and_large_scoring_is_finite():
    model = KANCellWriteResidualNQS(2, 8, 101)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert float(model.cell.candidate_kan_scale.numpy()) != 0.0
    assert np.isfinite(float(model.cell.candidate_kan_scale.numpy()))
    assert float(model.cell.kan_cell_write_scale.numpy()) != 0.0
    assert np.isfinite(float(model.cell.kan_cell_write_scale.numpy()))
    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))
