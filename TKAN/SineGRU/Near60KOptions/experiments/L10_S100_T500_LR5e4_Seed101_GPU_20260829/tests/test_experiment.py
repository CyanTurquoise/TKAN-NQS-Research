import inspect

import numpy as np
import pytest
import tensorflow as tf

from SineGRU.Near60KOptions.BranchD12 import PeriodicBranchD12SineGRUNQS
from SineGRU.Near60KOptions.HiddenH66 import PeriodicHiddenH66SineGRUNQS
from physics import BarePeriodicHeisenbergHamiltonian, periodic_square_bonds
from protocol import (
    LATTICE_SIZE,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    VARIANTS,
    experiment_protocol,
)
from train import make_train_step


MODEL_CLASSES = {
    "branch_d12": PeriodicBranchD12SineGRUNQS,
    "hidden_h66": PeriodicHiddenH66SineGRUNQS,
}


@pytest.mark.parametrize("variant", tuple(VARIANTS))
def test_locked_protocol(variant):
    protocol = experiment_protocol(
        variant,
        LATTICE_SIZE,
        TRAIN_SAMPLES,
        STEPS,
        LEARNING_RATE,
        SEED,
        {},
    )
    assert protocol["lattice_size"] == 10
    assert protocol["num_spins"] == 100
    assert protocol["num_bonds"] == 200
    assert protocol["samples_per_step"] == 100
    assert protocol["steps"] == 500
    assert protocol["learning_rate"] == 5e-4
    assert protocol["seed"] == 101
    assert protocol["parameter_count"] == VARIANTS[variant]["parameter_count"]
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


@pytest.mark.parametrize("variant", tuple(VARIANTS))
def test_one_unconstrained_complex_vmc_update(variant):
    tf.keras.utils.set_random_seed(233)
    model = MODEL_CLASSES[variant](
        2,
        use_complex=True,
        h_symmetries=False,
        seed=233,
    )
    assert model.parameter_count == VARIANTS[variant]["parameter_count"]
    hamiltonian = BarePeriodicHeisenbergHamiltonian(2)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    before_rnn = [variable.numpy().copy() for variable in model.rnn.trainable_variables]
    before_dense = [variable.numpy().copy() for variable in model.dense.trainable_variables]
    before_phase = [variable.numpy().copy() for variable in model.dense_phase.trainable_variables]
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


def test_training_step_has_no_gradient_clipping():
    assert "clip_by_value" not in inspect.getsource(make_train_step)
