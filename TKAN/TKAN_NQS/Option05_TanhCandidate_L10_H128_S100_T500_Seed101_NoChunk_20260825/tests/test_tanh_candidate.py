"""Contracts proving the signed candidate is the only model change."""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from candidate_model import (
    SignedTanhCandidateSnakeTKANNQS,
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


PROJECT = Path(__file__).resolve().parents[1]
SOURCE_MODEL = PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
sys.path.insert(0, str(SOURCE_MODEL))
from model import ExperimentalSnakeTKANNQS  # noqa: E402
sys.path.pop(0)


def transfer_equal_weights(source, target):
    assert len(source.trainable_variables) == len(target.trainable_variables)
    for source_variable, target_variable in zip(
        source.trainable_variables, target.trainable_variables
    ):
        assert source_variable.shape == target_variable.shape
        target_variable.assign(source_variable)


def test_locked_protocol_and_sources():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert len(verified_sources()) == 9
    protocol = experiment_protocol(verified_sources())
    assert protocol["isolated_change"]["baseline"] == "sigmoid(candidate_preactivation)"
    assert protocol["isolated_change"]["variant"] == "tanh(candidate_preactivation)"
    assert protocol["apply_marshall_sign"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"


def test_parameter_shapes_and_initial_values_match_parent():
    parent = ExperimentalSnakeTKANNQS(
        option_id="option_05_wide_sine",
        lattice_size=2,
        units=8,
        seed=101,
    )
    variant = SignedTanhCandidateSnakeTKANNQS(
        lattice_size=2,
        units=8,
        seed=101,
    )
    assert len(parent.trainable_variables) == len(variant.trainable_variables)
    for parent_variable, variant_variable in zip(
        parent.trainable_variables, variant.trainable_variables
    ):
        assert parent_variable.shape == variant_variable.shape
        np.testing.assert_allclose(
            parent_variable.numpy(), variant_variable.numpy(), rtol=0.0, atol=0.0
        )
    production = build_model()
    assert production.parameter_count == EXPECTED_PARAMETER_COUNT
    assert len(production.cell.branches) == 5
    assert production.cell.sub_kan_input_dim == 4
    assert production.cell.sub_kan_output_dim == 8
    assert all(branch.grid_size == 8 for branch in production.cell.branches)


def test_equal_weight_cells_differ_only_by_signed_candidate():
    parent = ExperimentalSnakeTKANNQS(
        option_id="option_05_wide_sine",
        lattice_size=2,
        units=8,
        seed=101,
    )
    variant = SignedTanhCandidateSnakeTKANNQS(
        lattice_size=2,
        units=8,
        seed=202,
    )
    transfer_equal_weights(parent, variant)
    forced_bias = np.zeros((3 * parent.units,), np.float32)
    forced_bias[2 * parent.units :] = -2.0
    parent.cell.bias.assign(forced_bias)
    variant.cell.bias.assign(forced_bias)
    inputs = tf.constant([[1.0, 0.0], [0.0, 1.0]], tf.float32)
    states = parent.cell.get_initial_state(2, dtype=tf.float32)
    parent_hidden, parent_states = parent.cell(inputs, states, training=False)
    variant_hidden, variant_states = variant.cell(inputs, states, training=False)

    gates = tf.matmul(inputs, variant.cell.kernel)
    gates += tf.matmul(states[0], variant.cell.recurrent_kernel)
    gates += variant.cell.bias
    input_pre, forget_pre, candidate_pre = tf.split(gates, 3, axis=1)
    expected_variant_cell = (
        tf.sigmoid(forget_pre) * states[1]
        + tf.sigmoid(input_pre) * tf.tanh(candidate_pre)
    )
    expected_parent_cell = (
        tf.sigmoid(forget_pre) * states[1]
        + tf.sigmoid(input_pre) * tf.sigmoid(candidate_pre)
    )
    np.testing.assert_allclose(
        variant_states[1].numpy(), expected_variant_cell.numpy(), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        parent_states[1].numpy(), expected_parent_cell.numpy(), rtol=1e-6, atol=1e-6
    )
    for parent_branch, variant_branch in zip(parent_states[2:], variant_states[2:]):
        np.testing.assert_allclose(
            parent_branch.numpy(), variant_branch.numpy(), rtol=1e-6, atol=1e-6
        )
    assert np.any(variant_states[1].numpy() < 0.0)
    assert not np.allclose(parent_hidden.numpy(), variant_hidden.numpy())


def test_batch_independence_and_wavefunction_contract():
    model = SignedTanhCandidateSnakeTKANNQS(
        lattice_size=2,
        units=8,
        seed=101,
    )
    samples = tf.constant(
        [[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]], tf.float32
    )
    batched = model.log_probsamps(samples)
    single = model.log_probsamps(samples[:1])
    np.testing.assert_allclose(batched[0][:1].numpy(), single[0].numpy(), atol=1e-6)
    np.testing.assert_allclose(batched[1][:1].numpy(), single[1].numpy(), atol=1e-6)
    permutation = tf.constant([1, 0], tf.int32)
    permuted = model.log_probsamps(tf.gather(samples, permutation))
    inverse = tf.argsort(permutation)
    np.testing.assert_allclose(
        batched[0].numpy(), tf.gather(permuted[0], inverse).numpy(), atol=1e-6
    )
    np.testing.assert_allclose(
        batched[1].numpy(), tf.gather(permuted[1], inverse).numpy(), atol=1e-6
    )
    assert batched[0].shape == (2,)
    assert batched[1].shape == (2,)
    assert batched[1].dtype == tf.complex64

    all_states = tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(16, dtype=tf.int32)[:, None]
            // (2 ** tf.range(4, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )
    all_log_probabilities, all_log_amplitudes = model.log_probsamps(all_states)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(all_log_probabilities)).numpy(),
        1.0,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tf.math.real(all_log_amplitudes).numpy(),
        (0.5 * all_log_probabilities).numpy(),
        rtol=1e-6,
        atol=1e-6,
    )


def test_one_full_batch_update_is_finite():
    model = SignedTanhCandidateSnakeTKANNQS(
        lattice_size=2,
        units=8,
        seed=101,
    )
    hamiltonian = HeisenbergHamiltonian(2)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model, hamiltonian, optimizer, samples_per_step=4
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)

    samples = model.sample(4)
    with tf.GradientTape() as tape:
        _, log_amplitudes = model.log_probsamps(samples)
        local_energies = tf.stop_gradient(
            hamiltonian(model, samples, log_amplitudes)
        )
        centered = local_energies - tf.reduce_mean(local_energies)
        loss = 2.0 * tf.math.real(
            tf.reduce_mean(tf.math.conj(log_amplitudes) * centered)
        )
    gradients = tape.gradient(loss, model.trainable_variables)
    assert all(gradient is not None for gradient in gradients)
    assert all(np.all(np.isfinite(gradient.numpy())) for gradient in gradients)
