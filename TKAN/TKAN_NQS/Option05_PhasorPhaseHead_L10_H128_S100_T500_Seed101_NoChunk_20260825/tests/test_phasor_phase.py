"""Contracts for the fixed-vertical local phasor phase-head ablation."""

import numpy as np
import tensorflow as tf

from phasor_model import (
    PHASOR_OFFSET_BIASES,
    PhasorPhaseVerticalHiddenNQS,
    build_model,
)
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    LATTICE_SIZE,
    LEARNING_RATE,
    NUM_PHASORS,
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


def test_locked_protocol_and_parameter_arithmetic():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert NUM_PHASORS == 11
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    sources = verified_sources()
    assert len(sources) == 15
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_moss"] == 64
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_common_fixed_vertical_weights_are_exact_and_only_phase_head_changes():
    from phasor_model import VerticalHiddenSnakeTKANNQS

    parent = VerticalHiddenSnakeTKANNQS(
        lattice_size=2, units=8, seed=101
    )
    variant = PhasorPhaseVerticalHiddenNQS(
        lattice_size=2,
        units=8,
        num_phasors=11,
        seed=101,
    )
    parent_common = list(parent.trainable_variables)
    variant_common = list(variant.trainable_variables[: len(parent_common)])
    assert len(parent_common) == len(variant_common)
    for parent_variable, variant_variable in zip(parent_common, variant_common):
        assert parent_variable.shape == variant_variable.shape
        np.testing.assert_allclose(
            parent_variable.numpy(),
            variant_variable.numpy(),
            rtol=0.0,
            atol=0.0,
        )
    assert tuple(parent.phase_head.kernel.shape) == (8, 2)
    assert tuple(variant.phase_head.kernel.shape) == (8, 2)
    assert tuple(variant.phase_offset_head.kernel.shape) == (8, 20)
    assert tuple(variant.phase_offset_head.bias.shape) == (20,)
    np.testing.assert_array_equal(
        variant.phase_offset_head.kernel.numpy(), np.zeros((8, 20), np.float32)
    )
    np.testing.assert_allclose(
        variant.phase_offset_head.bias.numpy(),
        PHASOR_OFFSET_BIASES,
        rtol=0.0,
        atol=0.0,
    )


def test_phasor_equation_range_and_gradients():
    model = PhasorPhaseVerticalHiddenNQS(
        lattice_size=2,
        units=8,
        num_phasors=11,
        seed=101,
    )
    hidden = tf.random.stateless_normal((5, 8), seed=(1, 2))
    with tf.GradientTape() as tape:
        phases = model._site_phases(hidden)
        base = tf.constant(np.pi, tf.float32) * tf.nn.softsign(
            model.phase_head(hidden)
        )
        offsets = tf.reshape(model.phase_offset_head(hidden), (5, 2, 10))
        angles = tf.concat(
            (base[:, :, None], base[:, :, None] + offsets), axis=2
        )
        expected = tf.math.atan2(
            tf.reduce_sum(tf.sin(angles), axis=2),
            tf.reduce_sum(tf.cos(angles), axis=2),
        )
        objective = tf.reduce_sum(phases)
    np.testing.assert_allclose(phases.numpy(), expected.numpy(), atol=1e-6)
    assert phases.shape == (5, 2)
    assert np.all(phases.numpy() >= -np.pi)
    assert np.all(phases.numpy() <= np.pi)
    targeted_variables = list(model.phase_head.trainable_variables) + list(
        model.phase_offset_head.trainable_variables
    )
    gradients = tape.gradient(objective, targeted_variables)
    assert len(gradients) == 4
    assert all(gradient is not None for gradient in gradients)
    assert all(np.all(np.isfinite(gradient.numpy())) for gradient in gradients)
    assert all(np.any(gradient.numpy() != 0.0) for gradient in gradients)


def test_probability_and_sampling_are_exact_parent_at_fixed_common_weights():
    from phasor_model import VerticalHiddenSnakeTKANNQS

    parent = VerticalHiddenSnakeTKANNQS(
        lattice_size=2, units=8, seed=101
    )
    variant = PhasorPhaseVerticalHiddenNQS(
        lattice_size=2,
        units=8,
        num_phasors=11,
        seed=101,
    )
    states = all_binary_states(4)
    parent_logp, parent_logpsi = parent.log_probsamps(states)
    variant_logp, variant_logpsi = variant.log_probsamps(states)
    np.testing.assert_allclose(
        parent_logp.numpy(), variant_logp.numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        tf.math.real(variant_logpsi).numpy(),
        (0.5 * variant_logp).numpy(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        parent_logpsi.numpy(), variant_logpsi.numpy(), rtol=1e-5, atol=1e-5
    )
    tf.random.set_seed(777)
    parent_samples = parent.sample(32)
    tf.random.set_seed(777)
    variant_samples = variant.sample(32)
    np.testing.assert_array_equal(parent_samples.numpy(), variant_samples.numpy())


def test_exact_normalization_batch_independence_and_permutation():
    model = PhasorPhaseVerticalHiddenNQS(
        lattice_size=2,
        units=8,
        num_phasors=11,
        seed=101,
    )
    states = all_binary_states(4)
    logp, logpsi = model.log_probsamps(states)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(logp)).numpy(), 1.0, rtol=1e-5, atol=1e-5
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


def test_full_batch_update_and_large_scoring_are_finite():
    model = PhasorPhaseVerticalHiddenNQS(
        lattice_size=2,
        units=8,
        num_phasors=11,
        seed=101,
    )
    before_offsets = [
        variable.numpy().copy()
        for variable in model.phase_offset_head.trainable_variables
    ]
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert any(
        not np.array_equal(before, variable.numpy())
        for before, variable in zip(
            before_offsets, model.phase_offset_head.trainable_variables
        )
    )
    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))
