import hashlib
import itertools
from pathlib import Path

import numpy as np
import tensorflow as tf

from parityAffect.model import PeriodicRNN

from model import CorrectedMultiBranchSnakeTKANNQS
from physics import HeisenbergHamiltonian
from protocol import (
    LATTICE_SIZE,
    LEARNING_RATE,
    RNN_UNITS,
    SEED,
    STEPS,
    TKAN_BRANCH_CONFIGS,
    TKAN_UNITS,
    TRAIN_SAMPLES,
)
from train import make_train_step


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parents[2]


def configurations(num_spins):
    return tf.constant(list(itertools.product((0.0, 1.0), repeat=num_spins)), tf.float32)


def test_locked_comparison_protocol():
    assert LATTICE_SIZE == 6
    assert STEPS == 100
    assert TRAIN_SAMPLES == 100
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert RNN_UNITS == 64
    assert TKAN_UNITS == 128
    assert TKAN_BRANCH_CONFIGS == (0, 1, 2, 3, 4)


def test_parameter_counts_are_nearly_matched():
    rnn = PeriodicRNN(2, arm="baseline", units=64, seed=101)
    tkan = CorrectedMultiBranchSnakeTKANNQS(2, units=128, seed=101)
    assert rnn.parameter_count == 50_564
    assert tkan.parameter_count == 52_438
    assert abs(tkan.parameter_count - rnn.parameter_count) / rnn.parameter_count < 0.04


def test_corrected_tkan_state_and_public_interfaces():
    model = CorrectedMultiBranchSnakeTKANNQS(2, units=8, seed=7)
    samples = model.sample(32)
    log_probability, log_psi = model.log_probsamps(samples)
    assert samples.shape == (32, 4)
    assert samples.dtype == tf.float32
    assert log_probability.shape == (32,)
    assert log_probability.dtype == tf.float32
    assert log_psi.shape == (32,)
    assert log_psi.dtype == tf.complex64
    states = model._zero_states(3)
    _, new_states = model.cell(tf.zeros((3, 2)), states, training=False)
    assert len(new_states) == 7
    assert [tuple(state.shape) for state in new_states] == [
        (3, 8),
        (3, 8),
        (3, 2),
        (3, 2),
        (3, 2),
        (3, 2),
        (3, 2),
    ]


def test_multibranch_tkan_is_batch_independent():
    model = CorrectedMultiBranchSnakeTKANNQS(2, units=8, seed=11)
    target = tf.constant([[0.0, 1.0, 1.0, 0.0]])
    companions = tf.constant(
        [
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
        ]
    )
    target_probability, target_psi = model.log_probsamps(target)
    batch_probability, batch_psi = model.log_probsamps(tf.concat((target, companions), axis=0))
    np.testing.assert_allclose(batch_probability[0], target_probability[0], rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(batch_psi[0], target_psi[0], rtol=0.0, atol=1e-5)


def test_both_models_are_exactly_normalized_on_l2():
    all_configs = configurations(4)
    for model in (
        PeriodicRNN(2, arm="baseline", units=8, seed=13),
        CorrectedMultiBranchSnakeTKANNQS(2, units=8, seed=13),
    ):
        log_probability, _ = model.log_probsamps(all_configs)
        np.testing.assert_allclose(
            tf.reduce_sum(tf.exp(log_probability)),
            1.0,
            rtol=1e-6,
            atol=1e-6,
        )


def test_all_tkan_variables_receive_finite_nonzero_gradients():
    model = CorrectedMultiBranchSnakeTKANNQS(2, units=8, seed=17)
    all_configs = configurations(4)
    with tf.GradientTape() as tape:
        log_probability, log_psi = model.log_probsamps(all_configs)
        loss = tf.reduce_sum(log_probability) + tf.reduce_sum(tf.math.imag(log_psi))
    gradients = tape.gradient(loss, model.trainable_variables)
    assert all(gradient is not None for gradient in gradients)
    assert all(bool(tf.reduce_all(tf.math.is_finite(gradient))) for gradient in gradients)
    assert all(float(tf.linalg.global_norm([gradient])) > 0.0 for gradient in gradients)


def test_one_vmc_update_is_finite_for_both_models():
    for index, model in enumerate(
        (
            PeriodicRNN(2, arm="baseline", units=8, seed=19),
            CorrectedMultiBranchSnakeTKANNQS(2, units=8, seed=20),
        )
    ):
        hamiltonian = HeisenbergHamiltonian(2, bond_chunk=4)
        optimizer = tf.keras.optimizers.Adam(5e-4)
        before = [variable.numpy().copy() for variable in model.trainable_variables]
        values = make_train_step(
            model,
            hamiltonian,
            optimizer,
            samples_per_step=4,
            energy_sample_chunk=2,
        )()
        assert all(bool(tf.reduce_all(tf.math.is_finite(value))) for value in values)
        assert any(
            np.any(old != variable.numpy())
            for old, variable in zip(before, model.trainable_variables)
        ), index


def test_checkpoint_tracks_every_kan_branch(tmp_path):
    model = CorrectedMultiBranchSnakeTKANNQS(2, units=8, seed=23)
    checkpoint = tf.train.Checkpoint(model=model).write(str(tmp_path / "model"))
    names = [name for name, _ in tf.train.list_variables(checkpoint)]
    for branch in range(5):
        assert any(f"kan_branch_{branch}" in name for name in names)


def test_corrected_source_and_unchanged_workflow_hashes():
    corrected_source = WORKSPACE / "TKAN" / "OriginalModel" / "tkan" / "tkan.py"
    assert hashlib.sha256(corrected_source.read_bytes()).hexdigest() == (
        "91117202c836552eb6393f56e6c496d42b0ec492e1cc1c3770e642de47516316"
    )
    text = corrected_source.read_text()
    assert "tf.transpose(sub_outputs, perm=(1, 0, 2))" in text
    pairs = (
        (WORKSPACE / "parityAffect" / "physics.py", PROJECT / "physics.py"),
        (WORKSPACE / "parityAffect" / "train.py", PROJECT / "train.py"),
    )
    for original, isolated in pairs:
        assert hashlib.sha256(original.read_bytes()).digest() == hashlib.sha256(
            isolated.read_bytes()
        ).digest()
