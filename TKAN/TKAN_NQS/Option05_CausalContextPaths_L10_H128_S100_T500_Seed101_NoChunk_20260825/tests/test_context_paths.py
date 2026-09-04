"""Contracts for the causal-context path ablations."""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parents[1]
SOURCE_MODEL = (
    PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
)
sys.path.insert(0, str(SOURCE_MODEL))
from model import SnakeTKANOptionNQS  # noqa: E402
sys.path.pop(0)

from context_models import (  # noqa: E402
    ARM_MODELS,
    PhaseOnlyVerticalContextNQS,
    ProbabilityOnlyVerticalContextNQS,
    RowTurnCorrectedVerticalHiddenNQS,
    build_model,
)
from protocol import (  # noqa: E402
    EXPECTED_PARAMETER_COUNT,
    LATTICE_SIZE,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from run_arm import (  # noqa: E402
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


def assert_same_variables(parent, variant):
    assert len(parent.trainable_variables) == len(variant.trainable_variables)
    for parent_variable, variant_variable in zip(
        parent.trainable_variables, variant.trainable_variables
    ):
        assert parent_variable.shape == variant_variable.shape
        np.testing.assert_allclose(
            parent_variable.numpy(),
            variant_variable.numpy(),
            rtol=0.0,
            atol=0.0,
        )


def test_locked_protocol_sources_and_capacity():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    sources = verified_sources()
    assert len(sources) == 15
    for arm_id in ARM_MODELS:
        protocol = experiment_protocol(arm_id, sources)
        assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
        assert protocol["isolated_change"]["trainable_parameters_added"] == 0
        assert protocol["apply_marshall_sign"] is False
        assert protocol["h_symmetries_u1"] is False
        assert protocol["l_symmetries_c4v"] is False
        assert protocol["spin_parity"] is False
        assert protocol["global_spin_flip_z2"] is False
        assert protocol["local_energy_batching"] == "all_samples_all_bonds"
        assert protocol["chunking"] is False


def test_all_initial_weights_scan_and_parameter_count_match_parent():
    for model_class in ARM_MODELS.values():
        parent = SnakeTKANOptionNQS(
            lattice_size=2,
            option_id="option_05_wide_sine",
            units=8,
            seed=101,
        )
        variant = model_class(lattice_size=2, units=8, seed=101)
        assert_same_variables(parent, variant)
        np.testing.assert_array_equal(
            parent.scan_indices.numpy(), variant.scan_indices.numpy()
        )
        np.testing.assert_array_equal(
            parent.inverse_scan_indices.numpy(),
            variant.inverse_scan_indices.numpy(),
        )
    for arm_id in ARM_MODELS:
        assert build_model(arm_id).parameter_count == EXPECTED_PARAMETER_COUNT


def test_frontier_mapping_distinct_context_mask_and_row_turn_equation():
    phase_model = PhaseOnlyVerticalContextNQS(
        lattice_size=3, units=8, seed=101
    )
    expected_x = [0, 1, 2, 2, 1, 0, 0, 1, 2]
    observed_x = [
        int(phase_model._physical_x(tf.constant(index)).numpy())
        for index in range(9)
    ]
    assert observed_x == expected_x
    sentinel = tf.ones((1, 8), tf.float32)
    observed_use = [
        bool(
            tf.reduce_any(
                tf.not_equal(
                    phase_model._distinct_vertical_hidden(
                        tf.constant(index), sentinel
                    ),
                    0.0,
                )
            ).numpy()
        )
        for index in range(9)
    ]
    assert observed_use == [False, False, False, False, True, True, False, True, True]

    row_model = RowTurnCorrectedVerticalHiddenNQS(
        lattice_size=3, units=8, seed=101
    )
    chain = 2.0 * tf.ones((1, 8), tf.float32)
    upper = 2.0 * tf.ones((1, 8), tf.float32)
    np.testing.assert_array_equal(
        row_model._mixed_recurrent_hidden(tf.constant(3), chain, upper).numpy(),
        upper.numpy(),
    )
    np.testing.assert_array_equal(
        row_model._mixed_recurrent_hidden(tf.constant(4), chain, upper).numpy(),
        (chain + upper).numpy(),
    )


def test_phase_only_keeps_parent_probabilities_and_sampling():
    parent = SnakeTKANOptionNQS(
        lattice_size=2,
        option_id="option_05_wide_sine",
        units=8,
        seed=101,
    )
    variant = PhaseOnlyVerticalContextNQS(
        lattice_size=2, units=8, seed=101
    )
    states = all_binary_states(4)
    parent_logp, _ = parent.log_probsamps(states)
    variant_logp, variant_logpsi = variant.log_probsamps(states)
    np.testing.assert_allclose(
        parent_logp.numpy(), variant_logp.numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        tf.math.real(variant_logpsi).numpy(),
        (0.5 * variant_logp).numpy(),
        rtol=1e-6,
        atol=1e-6,
    )

    tf.random.set_seed(777)
    parent_samples = parent.sample(32)
    tf.random.set_seed(777)
    variant_samples = variant.sample(32)
    np.testing.assert_array_equal(parent_samples.numpy(), variant_samples.numpy())


def test_probability_only_keeps_parent_total_phase():
    parent = SnakeTKANOptionNQS(
        lattice_size=2,
        option_id="option_05_wide_sine",
        units=8,
        seed=101,
    )
    variant = ProbabilityOnlyVerticalContextNQS(
        lattice_size=2, units=8, seed=101
    )
    states = all_binary_states(4)
    parent_logp, parent_logpsi = parent.log_probsamps(states)
    variant_logp, variant_logpsi = variant.log_probsamps(states)
    np.testing.assert_allclose(
        tf.math.imag(parent_logpsi).numpy(),
        tf.math.imag(variant_logpsi).numpy(),
        rtol=0.0,
        atol=0.0,
    )
    assert not np.allclose(parent_logp.numpy(), variant_logp.numpy())


def test_exact_normalization_batch_independence_and_permutation():
    states = all_binary_states(4)
    permutation = tf.range(15, -1, -1)
    inverse = tf.argsort(permutation)
    for model_class in ARM_MODELS.values():
        model = model_class(lattice_size=2, units=8, seed=101)
        logp, logpsi = model.log_probsamps(states)
        np.testing.assert_allclose(
            tf.reduce_sum(tf.exp(logp)).numpy(),
            1.0,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            tf.math.real(logpsi).numpy(),
            (0.5 * logp).numpy(),
            rtol=1e-6,
            atol=1e-6,
        )
        singleton = model.log_probsamps(states[:1])
        np.testing.assert_allclose(logp[:1].numpy(), singleton[0].numpy(), atol=1e-6)
        np.testing.assert_allclose(logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6)
        permuted = model.log_probsamps(tf.gather(states, permutation))
        np.testing.assert_allclose(
            logp.numpy(), tf.gather(permuted[0], inverse).numpy(), atol=1e-6
        )
        np.testing.assert_allclose(
            logpsi.numpy(), tf.gather(permuted[1], inverse).numpy(), atol=1e-6
        )


def test_full_batch_updates_and_large_scoring_paths_are_finite():
    for model_class in ARM_MODELS.values():
        model = model_class(lattice_size=2, units=8, seed=101)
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
