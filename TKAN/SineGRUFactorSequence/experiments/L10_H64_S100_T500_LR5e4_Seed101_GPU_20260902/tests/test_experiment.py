import inspect

import numpy as np
import tensorflow as tf

from SineGRU import PeriodicSineGRUNQS
from SineGRUFactorSequence import PeriodicFactorSequenceNQS
from physics import BarePeriodicHeisenbergHamiltonian, periodic_square_bonds
from protocol import (
    ARMS,
    FULL_SINEGRU_Q,
    LATTICE_SIZE,
    LEARNING_RATE,
    PARAMETER_COUNTS,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    experiment_protocol,
)
from train import make_train_step


def make_model(arm, seed):
    if arm == FULL_SINEGRU_Q:
        return PeriodicSineGRUNQS(
            2,
            use_complex=True,
            h_symmetries=False,
            seed=seed,
        )
    return PeriodicFactorSequenceNQS(
        2,
        arm=arm,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
    )


def test_locked_protocol_sequence():
    assert len(ARMS) == 4
    for index, arm in enumerate(ARMS):
        protocol = experiment_protocol(
            arm,
            LATTICE_SIZE,
            TRAIN_SAMPLES,
            STEPS,
            LEARNING_RATE,
            SEED,
            {},
        )
        assert protocol["sequence_index"] == index
        assert protocol["lattice_size"] == 10
        assert protocol["num_spins"] == 100
        assert protocol["num_bonds"] == 200
        assert protocol["samples_per_step"] == 100
        assert protocol["steps"] == 500
        assert protocol["learning_rate"] == 5e-4
        assert protocol["seed"] == 101
        assert protocol["parameter_count"] == PARAMETER_COUNTS[arm]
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


def test_one_unconstrained_complex_vmc_update_per_arm():
    hamiltonian = BarePeriodicHeisenbergHamiltonian(2)
    for index, arm in enumerate(ARMS):
        seed = 173 + index
        tf.keras.utils.set_random_seed(seed)
        model = make_model(arm, seed)
        assert model.parameter_count == PARAMETER_COUNTS[arm]
        optimizer = tf.keras.optimizers.Adam(5e-4)
        before = [variable.numpy().copy() for variable in model.trainable_variables]
        outputs = make_train_step(model, hamiltonian, optimizer, 4)()
        assert all(bool(tf.reduce_all(tf.math.is_finite(output))) for output in outputs)
        assert float(outputs[-1]) > 0.0
        assert any(
            np.any(old != variable.numpy())
            for old, variable in zip(before, model.trainable_variables)
        )


def test_training_step_has_no_gradient_clipping():
    assert "clip_by_value" not in inspect.getsource(make_train_step)
