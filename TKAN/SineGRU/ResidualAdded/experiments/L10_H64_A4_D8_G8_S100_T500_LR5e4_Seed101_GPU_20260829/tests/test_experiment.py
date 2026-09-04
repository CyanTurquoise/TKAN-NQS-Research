import inspect

import numpy as np
import tensorflow as tf

from SineGRU.ResidualAdded import PeriodicResidualAddedSineGRUNQS
from physics import BarePeriodicHeisenbergHamiltonian, periodic_square_bonds
from protocol import (
    BRANCH_INPUT_DIM,
    BRANCH_OUTPUT_DIM,
    EXPECTED_PARAMETER_COUNT,
    GRID_SIZE,
    HIDDEN_UNITS,
    LATTICE_SIZE,
    LEARNING_RATE,
    NUM_BRANCHES,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    experiment_protocol,
)
from train import make_train_step


def test_locked_protocol():
    protocol = experiment_protocol(
        LATTICE_SIZE,
        TRAIN_SAMPLES,
        STEPS,
        LEARNING_RATE,
        SEED,
        {},
    )
    assert HIDDEN_UNITS == 64
    assert BRANCH_INPUT_DIM == 4
    assert BRANCH_OUTPUT_DIM == 8
    assert GRID_SIZE == 8
    assert NUM_BRANCHES == 5
    assert protocol["lattice_size"] == 10
    assert protocol["num_spins"] == 100
    assert protocol["num_bonds"] == 200
    assert protocol["samples_per_step"] == 100
    assert protocol["steps"] == 500
    assert protocol["learning_rate"] == 5e-4
    assert protocol["seed"] == 101
    assert protocol["parameter_count"] == 57_564
    assert protocol["isolated_change"]["trainable_parameters_added"] == 1_024
    assert protocol["isolated_change"]["initializer"] == "zeros"
    assert protocol["use_complex"] is True
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spin_parity"] is False
    assert protocol["gradient_clip"] is None
    assert protocol["probability_clipping"] is False
    assert protocol["connected_configurations_per_step"] == 20_000


def test_periodic_square_bond_contract():
    bonds = periodic_square_bonds(10)
    assert len(bonds) == 200
    assert len(set(bonds)) == 200
    assert all(0 <= first < 100 and 0 <= second < 100 for first, second in bonds)


def test_one_unconstrained_complex_vmc_update():
    tf.keras.utils.set_random_seed(173)
    model = PeriodicResidualAddedSineGRUNQS(
        2,
        use_complex=True,
        h_symmetries=False,
        seed=173,
    )
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    hamiltonian = BarePeriodicHeisenbergHamiltonian(2)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    before_rnn = [variable.numpy().copy() for variable in model.rnn.trainable_variables]
    before_dense = [variable.numpy().copy() for variable in model.dense.trainable_variables]
    before_phase = [variable.numpy().copy() for variable in model.dense_phase.trainable_variables]
    before_candidate_residual = model.cell.candidate_affine_spin_kernel.numpy().copy()
    before_update_residual = model.cell.update_affine_spin_kernel.numpy().copy()
    outputs = make_train_step(model, hamiltonian, optimizer, 4)()
    assert all(bool(tf.reduce_all(tf.math.is_finite(output))) for output in outputs)
    assert float(outputs[-1]) > 0.0
    assert any(
        np.any(before != variable.numpy())
        for before, variable in zip(before_rnn, model.rnn.trainable_variables)
    )
    assert any(
        np.any(before != variable.numpy())
        for before, variable in zip(before_dense, model.dense.trainable_variables)
    )
    assert any(
        np.any(before != variable.numpy())
        for before, variable in zip(before_phase, model.dense_phase.trainable_variables)
    )
    assert np.any(
        before_candidate_residual
        != model.cell.candidate_affine_spin_kernel.numpy()
    )
    assert np.any(
        before_update_residual
        != model.cell.update_affine_spin_kernel.numpy()
    )


def test_training_step_has_no_gradient_clipping():
    assert "clip_by_value" not in inspect.getsource(make_train_step)
