"""Focused contracts for the horizontal periodic-wrap hidden arm."""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from horizontal_wrap_hidden_model import (
    HorizontalWrapHiddenNQS,
    PROBABILITY_KERNEL_SCALE,
    build_model,
)
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    LATTICE_SIZE,
    LEARNING_RATE,
    PROBABILITY_KERNEL_SCALE as PROTOCOL_PROBABILITY_KERNEL_SCALE,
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
PARENT_SOURCE = (
    PROJECT.parent
    / "Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
sys.path.insert(0, str(PARENT_SOURCE))
from init_models import ScaledProbabilityHeadInitNQS  # noqa: E402
sys.path.pop(0)


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def parent_model(lattice_size=2, units=8, seed=101):
    return ScaledProbabilityHeadInitNQS(
        lattice_size=lattice_size,
        units=units,
        seed=seed,
        kernel_scale=0.12,
    )


def test_locked_protocol_sources_and_h128_parameter_count():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert PROBABILITY_KERNEL_SCALE == 0.12
    assert PROTOCOL_PROBABILITY_KERNEL_SCALE == 0.12
    sources = verified_sources()
    assert len(sources) == 20
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_parent"] == 5
    assert protocol["parameter_difference_vs_moss"] == 136
    assert protocol["isolated_change"]["trainable_parameters_added"] == 5
    assert protocol["isolated_change"]["active_scan_indices"] == list(
        range(9, 100, 10)
    )
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spin_parity"] is False
    assert protocol["global_spin_flip_z2"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_parent_variables_initial_wavefunction_and_samples_are_exact():
    parent = parent_model()
    variant = build_model(lattice_size=2, units=8, seed=101)
    new_scale = variant.cell.branch_horizontal_wrap_hidden_scale
    np.testing.assert_array_equal(
        new_scale.numpy(), np.zeros((5,), np.float32)
    )
    variant_common = [
        variable
        for variable in variant.trainable_variables
        if variable is not new_scale
    ]
    assert variant.parameter_count == parent.parameter_count + 5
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

    states = all_binary_states(4)
    parent_logp, parent_logpsi = parent.log_probsamps(states)
    variant_logp, variant_logpsi = variant.log_probsamps(states)
    np.testing.assert_allclose(
        parent_logp.numpy(), variant_logp.numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        parent_logpsi.numpy(),
        variant_logpsi.numpy(),
        rtol=0.0,
        atol=0.0,
    )
    tf.random.set_seed(777)
    parent_samples = parent.sample(32)
    tf.random.set_seed(777)
    variant_samples = variant.sample(32)
    np.testing.assert_array_equal(
        parent_samples.numpy(), variant_samples.numpy()
    )


def test_boundary_schedule_cache_update_and_snake_coordinates():
    model = build_model(lattice_size=4, units=8, seed=101)
    value = tf.ones((2, 8), tf.float32)
    zero = tf.zeros((2, 8), tf.float32)
    for index in range(16):
        actual = model._horizontal_boundary_value(
            tf.constant(index), value
        )
        expected = value if index % 4 == 3 else zero
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())

    physical_x = tf.math.floordiv(model.scan_indices, model.L).numpy()
    np.testing.assert_array_equal(
        physical_x,
        np.asarray(
            [0, 1, 2, 3, 3, 2, 1, 0, 0, 1, 2, 3, 3, 2, 1, 0],
            np.int32,
        ),
    )
    cache = zero
    first_hidden = tf.ones((2, 8), tf.float32)
    second_hidden = 2.0 * first_hidden
    cache = model._updated_row_start_hidden(
        tf.constant(0), first_hidden, cache
    )
    cache = model._updated_row_start_hidden(
        tf.constant(1), second_hidden, cache
    )
    np.testing.assert_array_equal(cache.numpy(), first_hidden.numpy())
    np.testing.assert_array_equal(
        model._horizontal_boundary_value(tf.constant(3), cache).numpy(),
        first_hidden.numpy(),
    )
    cache = model._updated_row_start_hidden(
        tf.constant(4), second_hidden, cache
    )
    np.testing.assert_array_equal(cache.numpy(), second_hidden.numpy())


def test_zero_scale_is_parent_cell_and_nonzero_scale_activates_branch_path():
    parent = parent_model()
    variant = build_model(lattice_size=2, units=8, seed=101)
    inputs = tf.constant([[1.0, 0.0]], tf.float32)
    upper_spin = tf.constant([[0.0, 1.0]], tf.float32)
    vertical_boundary_spin = tf.zeros((1, 2), tf.float32)
    vertical_boundary_hidden = tf.zeros((1, 8), tf.float32)
    horizontal_boundary_hidden = tf.ones((1, 8), tf.float32)
    states = [
        tf.ones((1, 8), tf.float32),
        tf.ones((1, 8), tf.float32),
        *[tf.ones((1, 8), tf.float32) for _ in range(5)],
    ]
    parent_hidden, parent_states = parent.cell(
        inputs,
        states,
        upper_spin,
        vertical_boundary_spin,
        vertical_boundary_hidden,
        training=False,
    )
    variant_hidden, variant_states = variant.cell(
        inputs,
        states,
        upper_spin,
        vertical_boundary_spin,
        vertical_boundary_hidden,
        horizontal_boundary_hidden,
        training=False,
    )
    np.testing.assert_allclose(
        parent_hidden.numpy(), variant_hidden.numpy(), rtol=0.0, atol=0.0
    )
    for parent_state, variant_state in zip(parent_states, variant_states):
        np.testing.assert_allclose(
            parent_state.numpy(),
            variant_state.numpy(),
            rtol=0.0,
            atol=0.0,
        )

    context_kernel = tf.ones((5, 8, 4), tf.float32)
    parent.cell.branch_hidden_context_kernel.assign(context_kernel)
    variant.cell.branch_hidden_context_kernel.assign(context_kernel)
    variant.cell.branch_horizontal_wrap_hidden_scale.assign(
        tf.ones((5,), tf.float32)
    )
    parent_hidden, parent_states = parent.cell(
        inputs,
        states,
        upper_spin,
        vertical_boundary_spin,
        vertical_boundary_hidden,
        training=False,
    )
    variant_hidden, variant_states = variant.cell(
        inputs,
        states,
        upper_spin,
        vertical_boundary_spin,
        vertical_boundary_hidden,
        horizontal_boundary_hidden,
        training=False,
    )
    np.testing.assert_allclose(
        parent_states[1].numpy(),
        variant_states[1].numpy(),
        rtol=0.0,
        atol=0.0,
    )
    assert not np.allclose(parent_hidden.numpy(), variant_hidden.numpy())
    assert any(
        not np.allclose(parent_state.numpy(), variant_state.numpy())
        for parent_state, variant_state in zip(
            parent_states[2:], variant_states[2:]
        )
    )


def test_exact_normalization_batch_independence_and_permutation():
    model = HorizontalWrapHiddenNQS(2, 8, 101)
    states = all_binary_states(4)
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
        atol=1e-6,
    )
    singleton = model.log_probsamps(states[:1])
    np.testing.assert_allclose(
        logp[:1].numpy(), singleton[0].numpy(), atol=1e-6
    )
    np.testing.assert_allclose(
        logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6
    )
    permutation = tf.range(15, -1, -1)
    inverse = tf.argsort(permutation)
    permuted_logp, permuted_logpsi = model.log_probsamps(
        tf.gather(states, permutation)
    )
    np.testing.assert_allclose(
        logp.numpy(),
        tf.gather(permuted_logp, inverse).numpy(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        logpsi.numpy(),
        tf.gather(permuted_logpsi, inverse).numpy(),
        atol=1e-6,
    )


def test_two_full_batch_updates_activate_scale_and_b20000_is_finite():
    model = HorizontalWrapHiddenNQS(2, 8, 101)
    scale = model.cell.branch_horizontal_wrap_hidden_scale
    optimizer = tf.keras.optimizers.Adam(5e-4)
    train_step = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )
    first = train_step()
    second = train_step()
    assert all(
        np.all(np.isfinite(value.numpy())) for value in (*first, *second)
    )
    assert np.any(scale.numpy() != 0.0)
    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))

    runtime = "\n".join(
        (PROJECT / name).read_text()
        for name in (
            "horizontal_wrap_hidden_model.py",
            "protocol.py",
            "run_experiment.py",
        )
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime
