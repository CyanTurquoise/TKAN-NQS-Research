"""Contracts for the phase-first optimizer schedule."""

import numpy as np
import tensorflow as tf

from phase_warmup_train import make_selected_variable_train_step
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    JOINT_STEPS,
    LATTICE_SIZE,
    LEARNING_RATE,
    PHASE_ONLY_STEPS,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from run_experiment import (
    HeisenbergHamiltonian,
    build_model,
    make_train_step,
    verified_sources,
    vertical_model,
)


def test_locked_protocol_model_identity_and_sources():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert PHASE_ONLY_STEPS == 125
    assert JOINT_STEPS == 375
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    sources = verified_sources()
    assert len(sources) == 15
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["source_model_modified"] is False
    assert protocol["apply_marshall_sign"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_imported_model_is_exact_fixed_vertical_parent():
    parent = vertical_model.VerticalHiddenSnakeTKANNQS(
        lattice_size=2, units=8, seed=101
    )
    scheduled = build_model(2, 8, 101)
    assert type(parent) is type(scheduled)
    assert len(parent.trainable_variables) == len(scheduled.trainable_variables)
    for parent_variable, scheduled_variable in zip(
        parent.trainable_variables, scheduled.trainable_variables
    ):
        assert parent_variable.shape == scheduled_variable.shape
        np.testing.assert_allclose(
            parent_variable.numpy(),
            scheduled_variable.numpy(),
            rtol=0.0,
            atol=0.0,
        )


def test_phase_only_then_joint_updates_exact_variable_groups_continuously():
    model = build_model(2, 8, 101)
    hamiltonian = HeisenbergHamiltonian(2)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    optimizer.build(model.trainable_variables)
    phase_variables = tuple(model.phase_head.trainable_variables)
    nonphase_variables = tuple(
        variable
        for variable in model.trainable_variables
        if all(variable is not phase_variable for phase_variable in phase_variables)
    )
    phase_step = make_selected_variable_train_step(
        model,
        hamiltonian,
        optimizer,
        phase_variables,
        samples_per_step=4,
    )
    joint_step = make_train_step(
        model,
        hamiltonian,
        optimizer,
        samples_per_step=4,
    )

    phase_before = [variable.numpy().copy() for variable in phase_variables]
    nonphase_before = [variable.numpy().copy() for variable in nonphase_variables]
    phase_outputs = phase_step()
    assert all(np.all(np.isfinite(value.numpy())) for value in phase_outputs)
    assert int(optimizer.iterations.numpy()) == 1
    assert any(
        not np.array_equal(before, variable.numpy())
        for before, variable in zip(phase_before, phase_variables)
    )
    assert all(
        np.array_equal(before, variable.numpy())
        for before, variable in zip(nonphase_before, nonphase_variables)
    )

    nonphase_before_joint = [
        variable.numpy().copy() for variable in nonphase_variables
    ]
    joint_outputs = joint_step()
    assert all(np.all(np.isfinite(value.numpy())) for value in joint_outputs)
    assert int(optimizer.iterations.numpy()) == 2
    assert any(
        not np.array_equal(before, variable.numpy())
        for before, variable in zip(nonphase_before_joint, nonphase_variables)
    )


def test_large_no_chunk_scoring_path_is_finite():
    model = build_model(2, 8, 101)
    repeated = tf.zeros((20_000, 4), tf.float32)
    log_probabilities, log_amplitudes = model.log_probsamps(repeated)
    assert log_probabilities.shape == (20_000,)
    assert log_amplitudes.shape == (20_000,)
    assert np.all(np.isfinite(log_probabilities.numpy()))
    assert np.all(np.isfinite(log_amplitudes.numpy()))
