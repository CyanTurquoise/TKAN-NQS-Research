"""Contracts for the direct-directional GRU experiment."""

import hashlib
import importlib.util
import inspect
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
sys.path.insert(0, str(SOURCE))

from energy import get_Heisenberg_Energy_Vectorized_square
from interactions import buildlattice_square
from RNN import MDDirectDirectionalGRU, MDPeriodic, periodic_cMDRNNWavefunction
from train import train_
from utils import LRSchedule_constant


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_model(units, size=2, seed=101):
    model = periodic_cMDRNNWavefunction(
        systemsize_x=size,
        systemsize_y=size,
        units=units,
        local_hilbert_space=2,
        cell=MDDirectDirectionalGRU,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
        tf_dtype=tf.float32,
    )
    model.log_probsamps(
        tf.zeros((2, size * size), tf.float32),
        symmetrize=False,
        parity=False,
    )
    return model


def trainable_variables(model):
    return (
        list(model.rnn.trainable_variables)
        + list(model.dense.trainable_variables)
        + list(model.dense_phase.trainable_variables)
    )


def parameter_count(model):
    return int(sum(np.prod(variable.shape) for variable in trainable_variables(model)))


def test_preserved_source_files_are_byte_identical():
    for name in ("energy.py", "interactions.py", "logger.py", "symmetries.py", "utils.py"):
        assert sha256(SOURCE / name) == sha256(SQUARE / name)


def test_original_mdperiodic_class_is_unchanged():
    spec = importlib.util.spec_from_file_location("original_moss_rnn", SQUARE / "RNN.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert inspect.getsource(MDPeriodic) == inspect.getsource(module.MDPeriodic)


def test_interface_shapes_and_exact_parameter_counts():
    for units, expected in ((70, 80_574), (60, 59_464)):
        cell = MDDirectDirectionalGRU(
            num_units=units,
            local_hilbert_size=2,
            seed=109,
            name=f"direct_{units}",
            dtype=tf.float32,
        )
        inputs = tuple(tf.zeros((3, 2), tf.float32) for _ in range(4))
        states = tuple(tf.zeros((3, units), tf.float32) for _ in range(4))
        output, state = cell(inputs, states)
        assert output.shape == (3, units)
        assert state.shape == (3, units)
        assert cell.Wupdate.shape == (4 * (units + 2), units)
        assert cell.Wreset.shape == (4 * (units + 2), units)
        assert cell.Wcandidate.shape == (4 * (units + 2), units)
        assert cell.Wmerge.shape == (4 * units, units)
        model = build_model(units, seed=109)
        assert parameter_count(model) == expected
        assert not model.rnn.non_trainable_variables


def test_cell_matches_direct_directional_equations():
    units = 5
    cell = MDDirectDirectionalGRU(
        num_units=units,
        local_hilbert_size=2,
        seed=127,
        name="equation",
        dtype=tf.float32,
    )
    inputs = tuple(
        tf.reshape(tf.range(6, dtype=tf.float32), (3, 2)) / (index + 3.0)
        for index in range(4)
    )
    states = tuple(
        tf.reshape(tf.range(15, dtype=tf.float32), (3, 5)) / (index + 5.0)
        for index in range(4)
    )
    output, state = cell(inputs, states)
    spin_context = tf.concat(inputs, axis=1)
    state_context = tf.concat(states, axis=1)
    direct_context = tf.concat((spin_context, state_context), axis=1)
    update = tf.nn.sigmoid(direct_context @ cell.Wupdate + cell.bupdate)
    reset = tf.nn.sigmoid(direct_context @ cell.Wreset + cell.breset)
    reset_states = tf.concat(tuple(reset * item for item in states), axis=1)
    candidate_context = tf.concat((spin_context, reset_states), axis=1)
    candidate = tf.nn.tanh(candidate_context @ cell.Wcandidate + cell.bcandidate)
    carried = state_context @ cell.Wmerge
    expected = update * candidate + (1.0 - update) * carried
    np.testing.assert_array_equal(output.numpy(), expected.numpy())
    np.testing.assert_array_equal(state.numpy(), expected.numpy())


def test_batch_independence_and_exact_l2_normalization():
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    for units in (70, 60):
        model = build_model(units, seed=131)
        target_logp, _ = model.log_probsamps(configurations[3:4], False, False)
        batch_logp, _ = model.log_probsamps(
            tf.concat((configurations[3:4], configurations[:3]), axis=0),
            False,
            False,
        )
        np.testing.assert_allclose(target_logp[0], batch_logp[0], rtol=0.0, atol=1e-6)
        logp, _ = model.log_probsamps(configurations, False, False)
        np.testing.assert_allclose(tf.reduce_sum(tf.exp(logp)), 1.0, rtol=1e-6, atol=1e-6)


def teacher_forced_log_terms(model, samples):
    num_samples = samples.shape[0]
    samples = tf.reshape(tf.cast(samples, tf.int32), (num_samples, model.Ny, model.Nx))
    samples_transpose = tf.transpose(samples, perm=(1, 2, 0))
    states = {}
    inputs = {}
    for ny in range(-2, model.Ny):
        for nx in range(-2, model.Nx + 2):
            states[f"{nx}{ny}"] = model.rnn.get_initial_state(
                batch_size=num_samples,
                dtype=model.tf_dtype,
            )
            inputs[f"{nx}{ny}"] = tf.zeros(
                (num_samples, model.local_hilbert_space),
                model.tf_dtype,
            )
    terms = []
    for ny in range(model.Ny):
        x_order = range(model.Nx) if ny % 2 == 0 else range(model.Nx - 1, -1, -1)
        for nx in x_order:
            horizontal = nx - 1 if ny % 2 == 0 else nx + 1
            periodic_horizontal = (nx + 1) % model.Nx if ny % 2 == 0 else (nx - 1) % model.Nx
            neighbor_inputs = (
                inputs[f"{horizontal}{ny}"],
                inputs[f"{nx}{ny - 1}"],
                inputs[f"{periodic_horizontal}{ny}"],
                inputs[f"{nx}{(ny + 1) % model.Ny}"],
            )
            neighbor_states = (
                states[f"{horizontal}{ny}"],
                states[f"{nx}{ny - 1}"],
                states[f"{periodic_horizontal}{ny}"],
                states[f"{nx}{(ny + 1) % model.Ny}"],
            )
            output, states[f"{nx}{ny}"] = model.rnn(neighbor_inputs, neighbor_states)
            probabilities = tf.nn.softmax(model.dense(output))
            selected = samples_transpose[nx, ny]
            one_hot = tf.one_hot(selected, model.local_hilbert_space, dtype=model.tf_dtype)
            terms.append(
                tf.math.log(
                    tf.reduce_sum(
                        tf.clip_by_value(probabilities, model.log_cutoff, 1.0) * one_hot,
                        axis=1,
                    )
                )
            )
            inputs[f"{nx}{ny}"] = one_hot
    return tf.stack(terms, axis=1)


def test_teacher_forced_prefix_causality():
    model = build_model(60, seed=133)
    configurations = tf.constant(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        tf.float32,
    )
    terms = teacher_forced_log_terms(model, configurations)
    np.testing.assert_array_equal(terms[0, :3].numpy(), terms[1, :3].numpy())


def test_count_is_independent_of_lattice_size_and_sampler_shape_is_finite():
    for units, expected in ((70, 80_574), (60, 59_464)):
        model_l2 = build_model(units, size=2, seed=137)
        model_l3 = build_model(units, size=3, seed=137)
        assert parameter_count(model_l2) == expected
        assert parameter_count(model_l3) == expected
        samples = model_l3.sample(4)
        logp, logpsi = model_l3.log_probsamps(samples, False, False)
        assert samples.shape == (4, 9)
        assert bool(tf.reduce_all(tf.math.is_finite(logp)))
        assert bool(tf.reduce_all(tf.math.is_finite(tf.math.real(logpsi))))
        assert bool(tf.reduce_all(tf.math.is_finite(tf.math.imag(logpsi))))


def test_finite_clipped_vmc_update_for_each_width():
    interactions = buildlattice_square(2, 2, bc="periodic")
    for index, units in enumerate((70, 60)):
        model = build_model(units, seed=149 + index)
        energy_function = get_Heisenberg_Energy_Vectorized_square(
            1.0,
            interactions,
            model.log_probsamps,
            marshall_sign=False,
            symmetrize=False,
            parity=False,
            tf_dtype=tf.float32,
        )
        variables = trainable_variables(model)
        optimizer = tf.keras.optimizers.Adam(5e-4)
        samples = model.sample(4)
        with tf.GradientTape() as tape:
            _, logpsi = model.log_probsamps(samples, False, False)
            local_energy = tf.stop_gradient(energy_function(samples, logpsi))
            cost = 2.0 * tf.math.real(
                tf.reduce_mean(tf.math.conj(logpsi) * local_energy)
                - tf.reduce_mean(tf.math.conj(logpsi)) * tf.reduce_mean(local_energy)
            )
        gradients = tape.gradient(cost, variables)
        gradients = [tf.clip_by_value(gradient, -10.0, 10.0) for gradient in gradients]
        optimizer.apply_gradients(zip(gradients, variables))
        assert bool(tf.math.is_finite(cost))
        assert all(bool(tf.reduce_all(tf.math.is_finite(item))) for item in gradients)
        assert bool(tf.reduce_all(tf.math.is_finite(tf.math.real(local_energy))))
        assert bool(tf.reduce_all(tf.math.is_finite(tf.math.imag(local_energy))))


def test_train_entrypoint_accepts_direct_cell_for_one_step(tmp_path):
    strategy = tf.distribute.OneDeviceStrategy("/CPU:0")
    config = {
        "seed": 173,
        "Hamiltonian": "AFHeisenberg",
        "boundary_condition": "periodic",
        "RNN_cell": "MDDirectDirectionalGRU",
        "Apply_MS": False,
        "Nx": 2,
        "Ny": 2,
        "units": 4,
        "use_complex": True,
        "num_samples": 4,
        "chunk_size": None,
        "lr": LRSchedule_constant(5e-4),
        "gradient_clip": True,
        "kernel_initializer": "glorot_uniform",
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
        "experiment_name": "direct_directional_train_smoke",
        "data_path_prepend": str(tmp_path),
        "scale": 1.0,
        "rate": 0.0,
        "strategy": strategy,
        "task_id": 0,
    }
    model, _, _ = train_(config)
    assert isinstance(model.rnn, MDDirectDirectionalGRU)
