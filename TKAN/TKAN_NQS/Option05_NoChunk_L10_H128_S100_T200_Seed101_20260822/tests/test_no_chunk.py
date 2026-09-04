import importlib.util
from pathlib import Path

import numpy as np
import tensorflow as tf

from model import ExperimentalSnakeTKANNQS
from physics import HeisenbergHamiltonian
from protocol import (
    CONNECTED_CONFIGURATIONS_PER_UPDATE,
    LATTICE_SIZE,
    LEARNING_RATE,
    MODEL_OPTION_ID,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
)
from train import make_train_step
from verify_sources import verified_source_manifest


PROJECT = Path(__file__).resolve().parents[1]
SOURCE_EXPERIMENT = PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"


def load_reference_physics():
    path = SOURCE_EXPERIMENT / "physics.py"
    spec = importlib.util.spec_from_file_location("reference_chunked_physics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_locked_full_batch_protocol_and_runtime_source():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 200
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert MODEL_OPTION_ID == "option_05_wide_sine"
    assert CONNECTED_CONFIGURATIONS_PER_UPDATE == 20_000

    runtime = "\n".join(
        (PROJECT / name).read_text()
        for name in ("train.py", "physics.py", "protocol.py", "run_experiment.py")
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime


def test_full_batch_local_energy_matches_reference_implementation():
    model = ExperimentalSnakeTKANNQS(
        lattice_size=2,
        option_id=MODEL_OPTION_ID,
        units=8,
        seed=101,
    )
    samples = tf.constant(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        tf.float32,
    )
    _, log_amplitudes = model.log_probsamps(samples)
    actual = HeisenbergHamiltonian(2)(model, samples, log_amplitudes)
    reference_module = load_reference_physics()
    expected = reference_module.HeisenbergHamiltonian(2, bond_chunk=2)(
        model,
        samples,
        log_amplitudes,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_one_full_batch_vmc_update_is_finite():
    model = ExperimentalSnakeTKANNQS(
        lattice_size=2,
        option_id=MODEL_OPTION_ID,
        units=8,
        seed=101,
    )
    hamiltonian = HeisenbergHamiltonian(2)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    before = [variable.numpy().copy() for variable in model.trainable_variables]
    values = make_train_step(
        model,
        hamiltonian,
        optimizer,
        samples_per_step=4,
    )()
    assert all(bool(tf.reduce_all(tf.math.is_finite(value))) for value in values)
    assert any(
        np.any(old != variable.numpy())
        for old, variable in zip(before, model.trainable_variables)
    )


def test_frozen_sources_and_reference_results_are_unchanged():
    assert len(verified_source_manifest()) == 4
