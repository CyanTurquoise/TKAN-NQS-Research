"""Contracts for A5/D8 branches on the vertical-wrap-spin winner."""

import numpy as np
import tensorflow as tf

from protocol import EXPECTED_PARAMETER_COUNT, experiment_protocol
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources
from wider_branch_model import WiderBranchVerticalWrapSpinNQS, build_model


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def test_protocol_sources_shapes_and_parameter_count():
    sources = verified_sources()
    assert len(sources) == 18
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_moss"] == 1_196
    assert protocol["isolated_change"]["trainable_parameters_added"] == 1_070
    assert protocol["sub_kan_input_dim"] == 5
    assert protocol["sub_kan_output_dim"] == 8
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    model = build_model()
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    assert model.sub_kan_input_dim == 5
    assert model.sub_kan_output_dim == 8
    assert tuple(model.cell.sub_tkan_recurrent_kernel_inputs.shape) == (5, 2, 5)
    assert tuple(model.cell.sub_tkan_recurrent_kernel_states.shape) == (5, 8, 5)
    assert tuple(model.cell.branch_hidden_context_kernel.shape) == (5, 128, 5)
    assert tuple(model.cell.branch_vertical_spin_kernel.shape) == (5, 2, 5)
    assert tuple(model.cell.branch_boundary_spin_kernel.shape) == (5, 2, 5)
    for branch in model.cell.branches:
        assert tuple(branch.frequency.shape) == (5, 8)


def test_normalization_batch_independence_and_permutation():
    model = WiderBranchVerticalWrapSpinNQS(2, 8, 101)
    states = all_binary_states(4)
    logp, logpsi = model.log_probsamps(states)
    np.testing.assert_allclose(tf.reduce_sum(tf.exp(logp)).numpy(), 1.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(tf.math.real(logpsi).numpy(), (0.5 * logp).numpy(), atol=1e-6)
    singleton = model.log_probsamps(states[:1])
    np.testing.assert_allclose(logp[:1].numpy(), singleton[0].numpy(), atol=1e-6)
    np.testing.assert_allclose(logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6)
    permutation = tf.range(15, -1, -1)
    inverse = tf.argsort(permutation)
    permuted = model.log_probsamps(tf.gather(states, permutation))
    np.testing.assert_allclose(logp.numpy(), tf.gather(permuted[0], inverse).numpy(), atol=1e-6)
    np.testing.assert_allclose(logpsi.numpy(), tf.gather(permuted[1], inverse).numpy(), atol=1e-6)


def test_full_update_and_large_scoring_are_finite():
    model = WiderBranchVerticalWrapSpinNQS(2, 8, 101)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(model, HeisenbergHamiltonian(2), optimizer, samples_per_step=4)()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))
