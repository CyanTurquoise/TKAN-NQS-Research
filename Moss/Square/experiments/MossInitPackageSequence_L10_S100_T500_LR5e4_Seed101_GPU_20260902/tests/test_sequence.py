"""Pre-run contracts for the cumulative initialization-package sequence."""

import hashlib
import itertools
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parents[1]
SQUARE = PROJECT.parents[1]
SOURCE = PROJECT / "source"
SNAPSHOT = PROJECT / "initializations/moss_package_sequence_seed101.npz"
BASE_SNAPSHOT = (
    PROJECT.parent
    / "MossResetInitFactorial_L10_S100_T500_LR5e4_Seed101_GPU_20260902"
    / "initializations/moss_factorial_seed101.npz"
)
sys.path.insert(0, str(SOURCE))

from energy import get_Heisenberg_Energy_Vectorized_square
from interactions import buildlattice_square
from RNN import MDFactorialDirectGRU, periodic_cMDRNNWavefunction
from train import train_
from utils import LRSchedule_constant


def configurations():
    return tf.constant(list(itertools.product((0.0, 1.0), repeat=4)), tf.float32)


def build_model(stage=None, base=False):
    model = periodic_cMDRNNWavefunction(
        2,
        2,
        70,
        cell=MDFactorialDirectGRU,
        use_complex=True,
        h_symmetries=False,
        seed=101,
        factorial_reset_alpha=1.0,
        tf_dtype=tf.float32,
    )
    model.log_probsamps(configurations(), False, False)
    if base:
        model.load_factorial_initialization(BASE_SNAPSHOT, "independent")
    else:
        model.load_initialization_package_sequence(SNAPSHOT, stage)
    return model


def variables(model):
    return (
        list(model.rnn.trainable_variables)
        + list(model.dense.trainable_variables)
        + list(model.dense_phase.trainable_variables)
    )


def fixed_batch_vmc(model, samples):
    energy_function = get_Heisenberg_Energy_Vectorized_square(
        1.0,
        buildlattice_square(2, 2, bc="periodic"),
        model.log_probsamps,
        marshall_sign=False,
        symmetrize=False,
        parity=False,
        tf_dtype=tf.float32,
    )
    trainable = variables(model)
    with tf.GradientTape() as tape:
        _, logpsi = model.log_probsamps(samples, False, False)
        local_energy = tf.stop_gradient(energy_function(samples, logpsi))
        loss = 2.0 * tf.math.real(
            tf.reduce_mean(tf.math.conj(logpsi) * local_energy)
            - tf.reduce_mean(tf.math.conj(logpsi)) * tf.reduce_mean(local_energy)
        )
    return loss, local_energy, trainable, tape.gradient(loss, trainable)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_preserved_source_files_are_byte_identical():
    for name in ("energy.py", "interactions.py", "logger.py", "symmetries.py", "utils.py"):
        assert sha256(SOURCE / name) == sha256(SQUARE / name)


def test_s0_is_exact_factorial_d_initial_function():
    baseline = build_model(base=True)
    stage0 = build_model(stage=0)
    for name in ("Wcandidate", "bcandidate", "Wupdate", "bupdate", "Wreset", "breset", "Wmerge"):
        np.testing.assert_array_equal(
            getattr(baseline.rnn, name).numpy(),
            getattr(stage0.rnn, name).numpy(),
        )
    for head in ("dense", "dense_phase"):
        np.testing.assert_array_equal(
            getattr(baseline, head).kernel.numpy(),
            getattr(stage0, head).kernel.numpy(),
        )
        np.testing.assert_array_equal(
            getattr(baseline, head).bias.numpy(),
            getattr(stage0, head).bias.numpy(),
        )
    baseline_logp, baseline_logpsi = baseline.log_probsamps(configurations(), False, False)
    stage_logp, stage_logpsi = stage0.log_probsamps(configurations(), False, False)
    np.testing.assert_array_equal(baseline_logp.numpy(), stage_logp.numpy())
    np.testing.assert_array_equal(baseline_logpsi.numpy(), stage_logpsi.numpy())


def test_s0_matches_factorial_d_fixed_batch_vmc_and_one_update():
    baseline = build_model(base=True)
    stage0 = build_model(stage=0)
    samples = configurations()[:4]
    loss_base, energy_base, variables_base, gradients_base = fixed_batch_vmc(baseline, samples)
    loss_stage, energy_stage, variables_stage, gradients_stage = fixed_batch_vmc(stage0, samples)
    np.testing.assert_array_equal(loss_base.numpy(), loss_stage.numpy())
    np.testing.assert_array_equal(energy_base.numpy(), energy_stage.numpy())
    for gradient_base, gradient_stage in zip(gradients_base, gradients_stage):
        np.testing.assert_array_equal(gradient_base.numpy(), gradient_stage.numpy())
    clipped_base = [tf.clip_by_value(item, -10.0, 10.0) for item in gradients_base]
    clipped_stage = [tf.clip_by_value(item, -10.0, 10.0) for item in gradients_stage]
    tf.keras.optimizers.Adam(5e-4).apply_gradients(zip(clipped_base, variables_base))
    tf.keras.optimizers.Adam(5e-4).apply_gradients(zip(clipped_stage, variables_stage))
    for variable_base, variable_stage in zip(variables_base, variables_stage):
        np.testing.assert_array_equal(variable_base.numpy(), variable_stage.numpy())


def test_adjacent_stages_change_only_declared_tensor_group():
    models = [build_model(stage=index) for index in range(4)]
    rnn_names = ("Wcandidate", "bcandidate", "Wupdate", "bupdate", "Wreset", "breset", "Wmerge")
    for name in rnn_names:
        if name == "Wmerge":
            np.testing.assert_array_equal(getattr(models[0].rnn, name), getattr(models[1].rnn, name))
            assert not np.array_equal(getattr(models[1].rnn, name), getattr(models[2].rnn, name))
            np.testing.assert_array_equal(getattr(models[2].rnn, name), getattr(models[3].rnn, name))
        elif name in ("Wcandidate", "bcandidate"):
            for left, right in ((0, 1), (1, 2)):
                np.testing.assert_array_equal(getattr(models[left].rnn, name), getattr(models[right].rnn, name))
            assert not np.array_equal(getattr(models[2].rnn, name), getattr(models[3].rnn, name))
        else:
            reference = getattr(models[0].rnn, name)
            for model in models[1:]:
                np.testing.assert_array_equal(reference, getattr(model.rnn, name))
    for head in ("dense", "dense_phase"):
        assert not np.array_equal(getattr(models[0], head).kernel, getattr(models[1], head).kernel)
        for left, right in ((1, 2), (2, 3)):
            np.testing.assert_array_equal(
                getattr(models[left], head).kernel,
                getattr(models[right], head).kernel,
            )


def test_shapes_counts_and_normalization_for_every_stage():
    for stage in range(4):
        model = build_model(stage=stage)
        assert sum(np.prod(variable.shape) for variable in variables(model)) == 80_574
        assert model.rnn.Wcandidate.shape == (288, 70)
        assert model.rnn.Wmerge.shape == (280, 70)
        logp, logpsi = model.log_probsamps(configurations(), False, False)
        np.testing.assert_allclose(tf.reduce_sum(tf.exp(logp)), 1.0, rtol=1e-6, atol=1e-6)
        assert bool(tf.reduce_all(tf.math.is_finite(tf.math.real(logpsi))))
        assert bool(tf.reduce_all(tf.math.is_finite(tf.math.imag(logpsi))))


def test_reset_gradients_are_active_for_every_stage():
    inputs = tuple(tf.ones((3, 2), tf.float32) * (index + 1) / 5.0 for index in range(4))
    states = tuple(tf.ones((3, 70), tf.float32) * (index + 1) / 7.0 for index in range(4))
    for stage in range(4):
        model = build_model(stage=stage)
        with tf.GradientTape() as tape:
            output, _ = model.rnn(inputs, states)
            loss = tf.reduce_sum(output)
        gradients = tape.gradient(loss, (model.rnn.Wreset, model.rnn.breset))
        assert all(gradient is not None for gradient in gradients)
        assert any(float(tf.linalg.global_norm([gradient])) > 0.0 for gradient in gradients)


def test_batch_independence_for_every_stage():
    configs = configurations()
    for stage in range(4):
        model = build_model(stage=stage)
        single, _ = model.log_probsamps(configs[3:4], False, False)
        batch, _ = model.log_probsamps(tf.concat((configs[3:4], configs[:3]), axis=0), False, False)
        np.testing.assert_allclose(single[0], batch[0], rtol=0.0, atol=1e-6)


def test_finite_vmc_update_for_every_stage():
    interactions = buildlattice_square(2, 2, bc="periodic")
    for stage in range(4):
        model = build_model(stage=stage)
        energy_function = get_Heisenberg_Energy_Vectorized_square(
            1.0,
            interactions,
            model.log_probsamps,
            marshall_sign=False,
            symmetrize=False,
            parity=False,
            tf_dtype=tf.float32,
        )
        trainable = variables(model)
        samples = configurations()[:4]
        with tf.GradientTape() as tape:
            _, logpsi = model.log_probsamps(samples, False, False)
            local_energy = tf.stop_gradient(energy_function(samples, logpsi))
            loss = 2.0 * tf.math.real(
                tf.reduce_mean(tf.math.conj(logpsi) * local_energy)
                - tf.reduce_mean(tf.math.conj(logpsi)) * tf.reduce_mean(local_energy)
            )
        gradients = tape.gradient(loss, trainable)
        gradients = [tf.clip_by_value(gradient, -10.0, 10.0) for gradient in gradients]
        tf.keras.optimizers.Adam(5e-4).apply_gradients(zip(gradients, trainable))
        assert bool(tf.math.is_finite(loss))
        assert all(bool(tf.reduce_all(tf.math.is_finite(gradient))) for gradient in gradients)


def test_train_entrypoint_accepts_sequence_stage(tmp_path):
    config = {
        "seed": 101,
        "Hamiltonian": "AFHeisenberg",
        "boundary_condition": "periodic",
        "RNN_cell": "MDFactorialDirectGRU",
        "Apply_MS": False,
        "Nx": 2,
        "Ny": 2,
        "units": 70,
        "use_complex": True,
        "num_samples": 4,
        "chunk_size": None,
        "lr": LRSchedule_constant(5e-4),
        "gradient_clip": True,
        "kernel_initializer": "glorot_uniform",
        "factorial_reset_alpha": 1.0,
        "factorial_initialization_mode": "independent",
        "factorial_initialization_path": str(SNAPSHOT),
        "initialization_package_stage": 0,
        "tf_dtype": tf.float32,
        "Tmax": 0.0,
        "num_warmup_steps": 0,
        "num_annealing_steps": 0,
        "num_equilibrium_steps": 1,
        "num_training_steps": 1,
        "h_symmetries": False,
        "l_symmetries": False,
        "spin_parity": False,
        "CKPT": False,
        "WRITE": False,
        "PRINT": True,
        "TRAIN": True,
        "experiment_name": "init_package_sequence_smoke",
        "data_path_prepend": str(tmp_path),
        "scale": 1.0,
        "rate": 0.0,
        "strategy": tf.distribute.OneDeviceStrategy("/CPU:0"),
        "task_id": 0,
    }
    model, _, _ = train_(config)
    assert isinstance(model.rnn, MDFactorialDirectGRU)
