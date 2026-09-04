import hashlib
import inspect
import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from SineGRU import PeriodicSineGRUNQS
from SineGRUMLP import PeriodicMLPGRUNQS, pair_shared_initialization
from physics import BarePeriodicHeisenbergHamiltonian, periodic_square_bonds
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    REFERENCE_SINEGRU_MODEL_SHA256,
    REFERENCE_SINEGRU_NQS_SHA256,
    experiment_protocol,
)
from train import make_train_step


EXPERIMENT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = Path(__file__).resolve().parents[4]
BASELINE_PROTOCOL = (
    PACKAGE_ROOT
    / "SineGRU"
    / "experiments"
    / "MossInitFactorial_L10_H64_A4_D8_G8_S100_T500_Seed101_20260902"
    / "results"
    / "sinegru_moss_init_factorial_l10_seed101_gpu1_fullbatch_20260902"
    / "native_recurrent_native_heads"
    / "protocol.json"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_pair(seed=101, lattice_size=2):
    keras.utils.set_random_seed(seed)
    parent = PeriodicSineGRUNQS(
        lattice_size,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
    )
    keras.utils.set_random_seed(seed)
    model = PeriodicMLPGRUNQS(
        lattice_size,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
    )
    pair_shared_initialization(model, parent)
    return parent, model


def test_protocol_matches_full_heisenberg_baseline():
    protocol = experiment_protocol({}, {"all_shared_tensors_bitwise_equal": True})
    baseline = json.loads(BASELINE_PROTOCOL.read_text())
    common = (
        "lattice_size",
        "num_spins",
        "boundary_condition",
        "num_bonds",
        "hidden_units",
        "branch_input_dim",
        "branch_output_dim",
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
    assert all(protocol[field] == baseline[field] for field in common)
    assert protocol["replaced_grid_size"] == baseline["grid_size"]
    assert protocol["training_diagonal_weight"] == 1.0
    assert protocol["training_off_diagonal_weight"] == 1.0
    assert protocol["chunking"] is False
    assert protocol["fallback"] is False


def test_parent_source_is_byte_identical_to_saved_baseline():
    assert sha256(PACKAGE_ROOT / "SineGRU/model.py") == REFERENCE_SINEGRU_MODEL_SHA256
    assert sha256(PACKAGE_ROOT / "SineGRU/nqs.py") == REFERENCE_SINEGRU_NQS_SHA256


def test_shared_initialization_and_parameter_count():
    parent, model = make_pair(seed=103)
    record = pair_shared_initialization(model, parent)
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    assert parent.parameter_count == EXPECTED_PARAMETER_COUNT
    assert all(item["max_abs_error"] == 0.0 for item in record.values())


def test_full_hamiltonian_contains_both_components():
    _, model = make_pair(seed=107)
    configurations = tf.constant(
        [[0, 1, 1, 0], [1, 0, 0, 1], [0, 0, 1, 1]],
        tf.float32,
    )
    _, logpsi = model.log_probsamps(
        configurations,
        symmetrize=False,
        parity=False,
    )
    hamiltonian = BarePeriodicHeisenbergHamiltonian(2)
    diagonal, off_diagonal, total, _, _ = hamiltonian.components(
        model,
        configurations,
        logpsi,
    )
    np.testing.assert_allclose(
        hamiltonian(model, configurations, logpsi),
        total,
    )
    np.testing.assert_allclose(
        total,
        tf.complex(diagonal, tf.zeros_like(diagonal)) + off_diagonal,
    )
    assert np.any(diagonal.numpy() != 0.0)
    assert np.any(np.abs(off_diagonal.numpy()) > 0.0)


def test_one_full_vmc_update_is_finite_and_updates_mlp():
    _, model = make_pair(seed=109)
    before = [
        variable.numpy().copy()
        for branch in model.cell.branches
        for variable in branch.trainable_variables
    ]
    hamiltonian = BarePeriodicHeisenbergHamiltonian(2)
    optimizer = keras.optimizers.Adam(5e-4)
    outputs = make_train_step(model, hamiltonian, optimizer, 32)()
    assert all(bool(tf.reduce_all(tf.math.is_finite(output))) for output in outputs)
    after = [
        variable.numpy()
        for branch in model.cell.branches
        for variable in branch.trainable_variables
    ]
    assert any(np.any(old != new) for old, new in zip(before, after))


def test_no_clipping_or_chunking_in_training_path():
    source = inspect.getsource(make_train_step)
    assert "centered_total" in source
    assert "clip_by_value" not in source
    assert "chunk" not in source
    assert len(periodic_square_bonds(10)) == 200
