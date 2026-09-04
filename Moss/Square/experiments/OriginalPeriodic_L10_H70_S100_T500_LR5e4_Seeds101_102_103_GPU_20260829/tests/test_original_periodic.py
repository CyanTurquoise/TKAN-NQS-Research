"""Smoke checks for the isolated byte-identical original Moss source."""

import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parents[1]
ORIGINAL = PROJECT.parents[1]
SOURCE = PROJECT / "source"
sys.path.insert(0, str(SOURCE))

from energy import get_Heisenberg_Energy_Vectorized_square
from interactions import buildlattice_square
from RNN import MDPeriodic, periodic_cMDRNNWavefunction


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parameter_count(model):
    variables = list(model.rnn.trainable_variables)
    variables += list(model.dense.trainable_variables)
    variables += list(model.dense_phase.trainable_variables)
    return int(sum(np.prod(variable.shape) for variable in variables))


def test_isolated_sources_are_byte_identical_to_original():
    for name in (
        "RNN.py",
        "train.py",
        "energy.py",
        "interactions.py",
        "logger.py",
        "symmetries.py",
        "utils.py",
    ):
        assert sha256(SOURCE / name) == sha256(ORIGINAL / name)


def test_periodic_complex_h70_sample_logprob_energy_and_count():
    model = periodic_cMDRNNWavefunction(
        systemsize_x=2,
        systemsize_y=2,
        units=70,
        local_hilbert_space=2,
        cell=MDPeriodic,
        use_complex=True,
        h_symmetries=False,
        seed=101,
        tf_dtype=tf.float32,
    )
    samples = model.sample(4)
    log_probabilities, log_amplitudes = model.log_probsamps(
        samples,
        symmetrize=False,
        parity=False,
    )
    interactions = buildlattice_square(2, 2, bc="periodic")
    energy_function = get_Heisenberg_Energy_Vectorized_square(
        1.0,
        interactions,
        model.log_probsamps,
        marshall_sign=False,
        symmetrize=False,
        parity=False,
        tf_dtype=tf.float32,
    )
    local_energies = energy_function(samples, log_amplitudes)
    assert samples.shape == (4, 4)
    assert log_probabilities.shape == (4,)
    assert log_amplitudes.shape == (4,)
    assert local_energies.shape == (4,)
    assert np.all(np.isfinite(log_probabilities.numpy()))
    assert np.all(np.isfinite(log_amplitudes.numpy()))
    assert np.all(np.isfinite(local_energies.numpy()))
    assert parameter_count(model) == 60_344
