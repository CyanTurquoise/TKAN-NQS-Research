import ast
import importlib.util
import re
from pathlib import Path

import numpy as np
import tensorflow as tf

from protocol import (
    ARMS,
    CONNECTED_CONFIGURATIONS_PER_UPDATE,
    LATTICE_SIZE,
    LEARNING_RATE,
    RNN_UNITS,
    SEED,
    STEPS,
    TKAN_UNITS,
    TRAIN_SAMPLES,
)
from run_arm import build_model, full_batch_physics, full_batch_train


PROJECT = Path(__file__).resolve().parents[1]


def load_local_verifier():
    path = PROJECT / "verify_sources.py"
    spec = importlib.util.spec_from_file_location("h118_h64_source_verifier", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_locked_protocol_and_parameter_counts():
    assert ARMS == ("tkan_h118", "rnn_h64")
    assert LATTICE_SIZE == 10
    assert TKAN_UNITS == 118
    assert RNN_UNITS == 64
    assert TRAIN_SAMPLES == 100
    assert STEPS == 200
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert CONNECTED_CONFIGURATIONS_PER_UPDATE == 20_000

    tkan, _ = build_model("tkan_h118", lattice_size=2)
    rnn, _ = build_model("rnn_h64", lattice_size=2)
    assert tkan.parameter_count == 49_908
    assert rnn.parameter_count == 50_564


def test_both_public_wavefunction_interfaces():
    for arm in ARMS:
        model, _ = build_model(arm, lattice_size=2)
        samples = model.sample(4)
        log_probability, log_psi = model.log_probsamps(samples)
        assert samples.shape == (4, 4)
        assert samples.dtype == tf.float32
        assert log_probability.shape == (4,)
        assert log_probability.dtype == tf.float32
        assert log_psi.shape == (4,)
        assert log_psi.dtype == tf.complex64


def test_one_full_batch_vmc_update_per_arm_is_finite():
    for arm in ARMS:
        model, _ = build_model(arm, lattice_size=2)
        hamiltonian = full_batch_physics.HeisenbergHamiltonian(2)
        optimizer = tf.keras.optimizers.Adam(5e-4)
        before = [variable.numpy().copy() for variable in model.trainable_variables]
        values = full_batch_train.make_train_step(
            model,
            hamiltonian,
            optimizer,
            samples_per_step=4,
        )()
        assert all(bool(tf.reduce_all(tf.math.is_finite(value))) for value in values)
        assert any(
            np.any(old != variable.numpy())
            for old, variable in zip(before, model.trainable_variables)
        ), arm


def test_sources_and_serial_launcher_contract():
    assert len(load_local_verifier().verified_source_manifest()) == 5
    launcher = (PROJECT / "scripts/run_serial.sh").read_text()
    assert launcher.index("--arm tkan_h118") < launcher.index("--arm rnn_h64")
    background_operator = re.compile(r"(^|[;\s])&([;\s]|$)")
    assert background_operator.search(launcher) is None
    ast.parse((PROJECT / "run_arm.py").read_text())
