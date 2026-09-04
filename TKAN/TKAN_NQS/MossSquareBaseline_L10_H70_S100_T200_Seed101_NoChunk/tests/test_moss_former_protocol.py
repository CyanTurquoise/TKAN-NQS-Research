"""Smoke and provenance tests for the unchanged Moss former-protocol runner."""

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from protocol import CHUNK_SIZE, experiment_protocol  # noqa: E402
from run_experiment import (  # noqa: E402
    make_energy,
    make_model,
    make_train_step,
    model_variables,
    native_preflight,
    parameter_count,
    verified_source_dependencies,
)


def test_source_hashes_match_unchanged_moss_files():
    dependencies = verified_source_dependencies()
    assert set(dependencies) == {
        "Moss/Square/RNN.py",
        "Moss/Square/energy.py",
        "Moss/Square/interactions.py",
        "Moss/Square/symmetries.py",
        "Moss/Square/train.py",
    }


def test_locked_protocol_is_no_chunk_and_matches_former_request():
    protocol = experiment_protocol(verified_source_dependencies())
    assert CHUNK_SIZE is None
    assert protocol["lattice_size"] == 10
    assert protocol["units"] == 70
    assert protocol["expected_parameter_count"] == 60_344
    assert protocol["samples_per_step"] == 100
    assert protocol["steps"] == 200
    assert protocol["learning_rate"] == 5e-4
    assert protocol["seed"] == 101
    assert protocol["chunking_enabled"] is False
    assert protocol["chunk_size"] is None
    assert protocol["use_complex"] is True
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["tensorflow_version_required"] == "2.17.1"
    assert os.environ["TF_USE_LEGACY_KERAS"] == "1"


def test_unchanged_moss_model_sample_score_and_parameter_contract():
    model = make_model(lattice_size=2, units=70, seed=101)
    samples, log_probabilities, log_amplitudes = native_preflight(model)
    assert samples.shape == (2, 4)
    assert log_probabilities.shape == (2,)
    assert log_amplitudes.shape == (2,)
    assert np.all(np.isfinite(log_probabilities.numpy()))
    assert np.all(np.isfinite(log_amplitudes.numpy()))
    assert parameter_count(model) == 60_344


def test_periodic_square_energy_is_finite_without_chunking():
    model = make_model(lattice_size=2, units=4, seed=11)
    samples, _, log_amplitudes = native_preflight(model)
    interactions, energy = make_energy(model, lattice_size=2)
    local_energies = energy(samples, log_amplitudes)
    assert len(interactions) == 8
    assert local_energies.shape == (2,)
    assert np.all(np.isfinite(local_energies.numpy()))


def test_one_no_chunk_training_step_is_finite_and_updates_phase_head():
    model = make_model(lattice_size=2, units=4, seed=13)
    native_preflight(model)
    _, energy = make_energy(model, lattice_size=2)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    train_step = make_train_step(model, energy, optimizer, samples_per_step=4)
    before = [variable.numpy().copy() for variable in model.dense_phase.trainable_variables]
    outputs = train_step()
    assert all(np.all(np.isfinite(output.numpy())) for output in outputs)
    assert any(
        np.any(reference != variable.numpy())
        for reference, variable in zip(before, model.dense_phase.trainable_variables)
    )
    assert all(gradient_variable.shape for gradient_variable in model_variables(model))
