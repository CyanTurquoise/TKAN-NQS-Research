import hashlib
import inspect
import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from SineGRU import PeriodicSineGRUNQS
from physics import (
    BarePeriodicHeisenbergHamiltonian,
    BarePeriodicOffDiagonalHamiltonian,
    periodic_square_bonds,
)
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    REFERENCE_MODEL_SHA256,
    REFERENCE_NQS_SHA256,
    experiment_protocol,
)
from train import make_train_step


EXPERIMENT = Path(__file__).resolve().parents[1]
SINEGRU = Path(__file__).resolve().parents[3]
BASELINE_PROTOCOL = (
    SINEGRU
    / "experiments"
    / "MossInitFactorial_L10_H64_A4_D8_G8_S100_T500_Seed101_20260902"
    / "results"
    / "sinegru_moss_init_factorial_l10_seed101_gpu1_fullbatch_20260902"
    / "native_recurrent_native_heads"
    / "protocol.json"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_locked_protocol_matches_full_h_baseline_except_objective():
    protocol = experiment_protocol({})
    baseline = json.loads(BASELINE_PROTOCOL.read_text())
    matched = (
        "lattice_size",
        "num_spins",
        "boundary_condition",
        "num_bonds",
        "hidden_units",
        "branch_input_dim",
        "branch_output_dim",
        "grid_size",
        "num_branches",
        "samples_per_step",
        "steps",
        "learning_rate",
        "learning_rate_schedule",
        "optimizer",
        "gradient_clip",
        "probability_clipping",
        "seed",
        "use_complex",
        "apply_marshall_sign",
        "h_symmetries_u1",
        "l_symmetries_c4v",
        "spin_parity",
    )
    assert all(protocol[field] == baseline[field] for field in matched)
    assert protocol["training_diagonal_weight"] == 0.0
    assert protocol["training_off_diagonal_weight"] == 1.0
    assert protocol["evaluation_hamiltonian"].endswith("heisenberg_full")


def test_active_model_sources_are_byte_identical_to_saved_baseline():
    assert sha256(SINEGRU / "model.py") == REFERENCE_MODEL_SHA256
    assert sha256(SINEGRU / "nqs.py") == REFERENCE_NQS_SHA256


def test_periodic_bond_contract():
    bonds = periodic_square_bonds(10)
    assert len(bonds) == 200
    assert len(set(bonds)) == 200


def test_offdiagonal_objective_excludes_nonzero_diagonal_term():
    keras.utils.set_random_seed(173)
    model = PeriodicSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=173,
    )
    samples = tf.zeros((3, 4), tf.float32)
    _, log_amplitudes = model.log_probsamps(
        samples,
        symmetrize=False,
        parity=False,
    )
    off_hamiltonian = BarePeriodicOffDiagonalHamiltonian(2)
    full_hamiltonian = BarePeriodicHeisenbergHamiltonian(2)
    diagonal, off_diagonal, total, _, _ = off_hamiltonian.components(
        model,
        samples,
        log_amplitudes,
    )
    np.testing.assert_allclose(
        off_hamiltonian(model, samples, log_amplitudes),
        off_diagonal,
    )
    np.testing.assert_allclose(
        full_hamiltonian(model, samples, log_amplitudes),
        total,
    )
    assert np.all(diagonal.numpy() != 0.0)
    np.testing.assert_allclose(off_diagonal.numpy(), 0.0)
    np.testing.assert_allclose(
        total,
        tf.complex(diagonal, tf.zeros_like(diagonal)) + off_diagonal,
    )


def test_one_offdiagonal_vmc_update_is_finite_and_trainable():
    keras.utils.set_random_seed(191)
    model = PeriodicSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=191,
    )
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    before = [variable.numpy().copy() for variable in model.trainable_variables]
    hamiltonian = BarePeriodicOffDiagonalHamiltonian(2)
    optimizer = keras.optimizers.Adam(5e-4)
    outputs = make_train_step(model, hamiltonian, optimizer, 32)()
    assert all(bool(tf.reduce_all(tf.math.is_finite(output))) for output in outputs)
    assert float(outputs[-1]) > 0.0
    assert any(
        np.any(old != variable.numpy())
        for old, variable in zip(before, model.trainable_variables)
    )


def test_training_step_has_no_gradient_clipping():
    assert "clip_by_value" not in inspect.getsource(make_train_step)
