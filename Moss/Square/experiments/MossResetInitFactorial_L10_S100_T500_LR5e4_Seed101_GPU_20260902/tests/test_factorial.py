"""Pre-run gates for the Moss reset-by-initialization factorial."""

import hashlib
import importlib.util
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
SNAPSHOT = PROJECT / "initializations/moss_factorial_seed101.npz"
sys.path.insert(0, str(SOURCE))

from energy import get_Heisenberg_Energy_Vectorized_square
from interactions import buildlattice_square
from RNN import MDFactorialDirectGRU, periodic_cMDRNNWavefunction
from train import train_
from utils import LRSchedule_constant


def original_module():
    spec = importlib.util.spec_from_file_location("factorial_original_moss", SQUARE / "RNN.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def all_l2_configurations():
    return tf.constant(list(itertools.product((0.0, 1.0), repeat=4)), tf.float32)


def build_original(seed=101):
    module = original_module()
    model = module.periodic_cMDRNNWavefunction(
        2,
        2,
        70,
        cell=module.MDPeriodic,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
        tf_dtype=tf.float32,
    )
    model.log_probsamps(all_l2_configurations(), False, False)
    return model


def build_factorial(alpha, mode, seed=101):
    model = periodic_cMDRNNWavefunction(
        2,
        2,
        70,
        cell=MDFactorialDirectGRU,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
        factorial_reset_alpha=alpha,
        tf_dtype=tf.float32,
    )
    model.log_probsamps(all_l2_configurations(), False, False)
    model.load_factorial_initialization(SNAPSHOT, mode)
    return model


def trainable_variables(model):
    return (
        list(model.rnn.trainable_variables)
        + list(model.dense.trainable_variables)
        + list(model.dense_phase.trainable_variables)
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vmc_loss(model, samples):
    energy_function = get_Heisenberg_Energy_Vectorized_square(
        1.0,
        buildlattice_square(2, 2, bc="periodic"),
        model.log_probsamps,
        marshall_sign=False,
        symmetrize=False,
        parity=False,
        tf_dtype=tf.float32,
    )
    with tf.GradientTape() as tape:
        _, logpsi = model.log_probsamps(samples, False, False)
        local_energy = tf.stop_gradient(energy_function(samples, logpsi))
        loss = 2.0 * tf.math.real(
            tf.reduce_mean(tf.math.conj(logpsi) * local_energy)
            - tf.reduce_mean(tf.math.conj(logpsi)) * tf.reduce_mean(local_energy)
        )
    variables = trainable_variables(model)
    return loss, local_energy, variables, tape.gradient(loss, variables)


def test_preserved_source_files_are_byte_identical():
    for name in ("energy.py", "interactions.py", "logger.py", "symmetries.py", "utils.py"):
        assert sha256(SOURCE / name) == sha256(SQUARE / name)


def test_snapshot_is_exact_original_moss_initialization():
    tf.keras.backend.clear_session()
    original = build_original()
    data = np.load(SNAPSHOT)
    pairs = (
        (original.rnn.W, "cell_W"),
        (original.rnn.b, "cell_b"),
        (original.rnn.Wg, "cell_Wg"),
        (original.rnn.bg, "cell_bg"),
        (original.rnn.Wmerge, "cell_Wmerge"),
        (original.dense.kernel, "amplitude_kernel"),
        (original.dense.bias, "amplitude_bias"),
        (original.dense_phase.kernel, "phase_kernel"),
        (original.dense_phase.bias, "phase_bias"),
    )
    for variable, key in pairs:
        np.testing.assert_array_equal(variable.numpy(), data[key])
    np.testing.assert_array_equal(data["cell_W"], data["cell_Wg"])
    np.testing.assert_array_equal(data["cell_b"], data["cell_bg"])


def test_arm_a_is_exact_moss_function_on_cell_and_full_l2_wavefunction():
    tf.keras.backend.clear_session()
    original = build_original()
    factorial = build_factorial(0.0, "moss_tied")
    inputs = tuple(tf.reshape(tf.range(6, dtype=tf.float32), (3, 2)) / 7.0 for _ in range(4))
    states = tuple(tf.reshape(tf.range(210, dtype=tf.float32), (3, 70)) / 211.0 for _ in range(4))
    original_output, _ = original.rnn(inputs, states)
    factorial_output, _ = factorial.rnn(inputs, states)
    np.testing.assert_array_equal(original_output.numpy(), factorial_output.numpy())
    configurations = all_l2_configurations()
    original_logp, original_logpsi = original.log_probsamps(configurations, False, False)
    factorial_logp, factorial_logpsi = factorial.log_probsamps(configurations, False, False)
    np.testing.assert_array_equal(original_logp.numpy(), factorial_logp.numpy())
    np.testing.assert_array_equal(original_logpsi.numpy(), factorial_logpsi.numpy())
    np.testing.assert_allclose(tf.reduce_sum(tf.exp(factorial_logp)), 1.0, rtol=1e-6, atol=1e-6)


def test_all_four_arms_are_paired_and_have_exact_counts():
    arms = {
        "A": build_factorial(0.0, "moss_tied"),
        "B": build_factorial(0.0, "independent"),
        "C": build_factorial(1.0, "moss_tied"),
        "D": build_factorial(1.0, "independent"),
    }
    for model in arms.values():
        assert sum(np.prod(v.shape) for v in trainable_variables(model)) == 80_574
        assert not model.rnn.non_trainable_variables
    for name in ("Wcandidate", "bcandidate", "Wmerge", "Wreset", "breset"):
        reference = getattr(arms["A"].rnn, name).numpy()
        for model in arms.values():
            np.testing.assert_array_equal(reference, getattr(model.rnn, name).numpy())
    for name in ("kernel", "bias"):
        for head in ("dense", "dense_phase"):
            reference = getattr(getattr(arms["A"], head), name).numpy()
            for model in arms.values():
                np.testing.assert_array_equal(
                    reference,
                    getattr(getattr(model, head), name).numpy(),
                )
    np.testing.assert_array_equal(arms["A"].rnn.Wupdate, arms["C"].rnn.Wupdate)
    np.testing.assert_array_equal(arms["B"].rnn.Wupdate, arms["D"].rnn.Wupdate)
    assert not np.array_equal(arms["A"].rnn.Wupdate, arms["B"].rnn.Wupdate)


def test_reset_off_gradients_are_zero_tensors_and_reset_on_gradients_are_active():
    inputs = tuple(tf.ones((3, 2), tf.float32) * (index + 1) / 5.0 for index in range(4))
    states = tuple(tf.ones((3, 70), tf.float32) * (index + 1) / 7.0 for index in range(4))
    for alpha, expect_active in ((0.0, False), (1.0, True)):
        model = build_factorial(alpha, "moss_tied")
        with tf.GradientTape() as tape:
            output, _ = model.rnn(inputs, states)
            loss = tf.reduce_sum(output)
        gradients = tape.gradient(loss, (model.rnn.Wreset, model.rnn.breset))
        assert all(gradient is not None for gradient in gradients)
        norms = [float(tf.linalg.global_norm([gradient])) for gradient in gradients]
        if expect_active:
            assert any(value > 0.0 for value in norms)
        else:
            assert all(value == 0.0 for value in norms)


def test_fixed_batch_vmc_loss_gradients_and_one_adam_update_match_moss():
    tf.keras.backend.clear_session()
    original = build_original()
    factorial = build_factorial(0.0, "moss_tied")
    samples = tf.constant(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
        tf.float32,
    )
    loss_o, energy_o, variables_o, gradients_o = vmc_loss(original, samples)
    loss_f, energy_f, variables_f, gradients_f = vmc_loss(factorial, samples)
    np.testing.assert_array_equal(loss_o.numpy(), loss_f.numpy())
    np.testing.assert_array_equal(energy_o.numpy(), energy_f.numpy())
    semantic_f = {
        "W": factorial.rnn.Wcandidate,
        "b": factorial.rnn.bcandidate,
        "Wg": factorial.rnn.Wupdate,
        "bg": factorial.rnn.bupdate,
        "Wmerge": factorial.rnn.Wmerge,
        "dense_kernel": factorial.dense.kernel,
        "dense_bias": factorial.dense.bias,
        "phase_kernel": factorial.dense_phase.kernel,
        "phase_bias": factorial.dense_phase.bias,
    }
    semantic_o = {
        "W": original.rnn.W,
        "b": original.rnn.b,
        "Wg": original.rnn.Wg,
        "bg": original.rnn.bg,
        "Wmerge": original.rnn.Wmerge,
        "dense_kernel": original.dense.kernel,
        "dense_bias": original.dense.bias,
        "phase_kernel": original.dense_phase.kernel,
        "phase_bias": original.dense_phase.bias,
    }
    gradient_o = {variable.ref(): gradient for variable, gradient in zip(variables_o, gradients_o)}
    gradient_f = {variable.ref(): gradient for variable, gradient in zip(variables_f, gradients_f)}
    for key in semantic_o:
        np.testing.assert_allclose(
            gradient_o[semantic_o[key].ref()].numpy(),
            gradient_f[semantic_f[key].ref()].numpy(),
            rtol=1e-6,
            atol=2e-7,
        )
    assert float(tf.linalg.global_norm([gradient_f[factorial.rnn.Wreset.ref()]])) == 0.0
    clipped_o = [tf.clip_by_value(item, -10.0, 10.0) for item in gradients_o]
    clipped_f = [tf.clip_by_value(item, -10.0, 10.0) for item in gradients_f]
    tf.keras.optimizers.Adam(5e-4).apply_gradients(zip(clipped_o, variables_o))
    tf.keras.optimizers.Adam(5e-4).apply_gradients(zip(clipped_f, variables_f))
    for key in semantic_o:
        np.testing.assert_allclose(
            semantic_o[key].numpy(),
            semantic_f[key].numpy(),
            rtol=1e-6,
            atol=2e-7,
        )


def test_batch_independence_for_all_arms():
    configurations = all_l2_configurations()
    for alpha, mode in ((0.0, "moss_tied"), (0.0, "independent"), (1.0, "moss_tied"), (1.0, "independent")):
        model = build_factorial(alpha, mode)
        target, _ = model.log_probsamps(configurations[3:4], False, False)
        batch, _ = model.log_probsamps(tf.concat((configurations[3:4], configurations[:3]), axis=0), False, False)
        np.testing.assert_allclose(target[0], batch[0], rtol=0.0, atol=1e-6)


def test_train_entrypoint_accepts_factorial_cell(tmp_path):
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
        "factorial_reset_alpha": 0.0,
        "factorial_initialization_mode": "moss_tied",
        "factorial_initialization_path": str(SNAPSHOT),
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
        "experiment_name": "factorial_train_smoke",
        "data_path_prepend": str(tmp_path),
        "scale": 1.0,
        "rate": 0.0,
        "strategy": tf.distribute.OneDeviceStrategy("/CPU:0"),
        "task_id": 0,
    }
    model, _, _ = train_(config)
    assert isinstance(model.rnn, MDFactorialDirectGRU)
