import inspect
import itertools
import json

import keras
import numpy as np
import tensorflow as tf
from tkan.tkan import TKANCell

import run_experiment
from model import (
    KAN_ARM,
    MLP_ARM,
    MLPTKANCell,
    branch_initialization_record,
    build_model,
    pair_shared_initialization,
)
from physics import BarePeriodicHeisenbergHamiltonian, periodic_square_bonds
from protocol import EXPECTED_PARAMETER_COUNT, experiment_protocol
from train import make_train_step


def make_pair(seed=101, lattice_size=2):
    keras.utils.set_random_seed(seed)
    kan = build_model(KAN_ARM, lattice_size, seed)
    keras.utils.set_random_seed(seed)
    mlp = build_model(MLP_ARM, lattice_size, seed)
    record = pair_shared_initialization(mlp, kan)
    return kan, mlp, record


def test_exact_parameter_match_and_branch_counts():
    kan, mlp, _ = make_pair()
    assert kan.parameter_count == EXPECTED_PARAMETER_COUNT
    assert mlp.parameter_count == EXPECTED_PARAMETER_COUNT
    kan_branch = kan.cell.tkan_sub_layers[0]
    mlp_branch = mlp.cell.tkan_sub_layers[0]
    assert sum(int(np.prod(v.shape)) for v in kan_branch.trainable_variables) == 34
    assert sum(int(np.prod(v.shape)) for v in mlp_branch.trainable_variables) == 34
    assert sum(int(np.prod(v.shape)) for v in kan_branch.non_trainable_variables) == 20
    assert len(mlp_branch.non_trainable_variables) == 0
    assert mlp_branch.hidden.kernel.shape == (2, 8)
    assert mlp_branch.output_layer.kernel.shape == (8, 2)


def test_shared_initialization_is_bitwise_equal():
    _, _, record = make_pair(seed=103)
    assert len(record) == 12
    assert all(item["max_abs_error"] == 0.0 for item in record.values())
    assert all(item["mlp_sha256"] == item["kan_sha256"] for item in record.values())


def test_branch_output_contract_and_record():
    kan, mlp, _ = make_pair(seed=107)
    record = branch_initialization_record(mlp, kan)
    assert record["probe_shape"] == [32, 2]
    assert record["mlp_output_shape"] == [32, 2]
    assert record["kan_output_shape"] == [32, 2]
    assert record["mlp_trainable_parameters"] == 34
    assert record["kan_trainable_parameters"] == 34


def test_original_tkan_call_path_is_inherited():
    assert MLPTKANCell.call is TKANCell.call
    assert MLPTKANCell._call_tensorflow is TKANCell._call_tensorflow


def test_state_sampling_scoring_and_normalization_contracts():
    for arm in (KAN_ARM, MLP_ARM):
        model = build_model(arm, 2, 109)
        states = model._zero_states(3)
        output, new_states = model.cell(tf.zeros((3, 2)), states, training=False)
        assert output.shape == (3, 128)
        assert [tuple(state.shape) for state in new_states] == [
            (3, 128),
            (3, 128),
            (3, 2),
        ]
        samples = model.sample(16)
        logp, logpsi = model.log_probsamps(samples)
        assert samples.shape == (16, 4)
        assert logp.shape == (16,)
        assert logpsi.shape == (16,)
        configurations = tf.constant(
            list(itertools.product((0.0, 1.0), repeat=4)),
            tf.float32,
        )
        all_logp, _ = model.log_probsamps(configurations)
        np.testing.assert_allclose(
            tf.reduce_sum(tf.exp(all_logp)),
            1.0,
            rtol=1e-6,
            atol=1e-6,
        )


def test_probability_path_has_no_floor_or_clip():
    kan = build_model(KAN_ARM, 2, 113)
    mlp = build_model(MLP_ARM, 2, 113)
    assert "clip_by_value" not in inspect.getsource(kan._site_probabilities)
    assert "clip_by_value" not in inspect.getsource(mlp._site_probabilities)


def test_mlp_batch_independence_and_prefix_causality():
    model = build_model(MLP_ARM, 3, 117)
    target = tf.constant([[0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]])
    companion = 1.0 - target
    target_logp, target_logpsi = model.log_probsamps(target)
    batch_logp, batch_logpsi = model.log_probsamps(
        tf.concat((target, companion), axis=0)
    )
    np.testing.assert_allclose(batch_logp[0], target_logp[0], atol=1e-6)
    np.testing.assert_allclose(batch_logpsi[0], target_logpsi[0], atol=1e-6)

    first = tf.constant([[0, 1, 0, 1, 1, 0, 0, 1, 0]], tf.int32)
    second = tf.constant([[0, 1, 0, 1, 0, 1, 1, 0, 1]], tf.int32)
    prefix_length = 4

    def next_probability(sequence):
        previous_spin = tf.zeros((1, 2), tf.float32)
        states = model._zero_states(1)
        for index in range(prefix_length + 1):
            hidden, states = model.cell(previous_spin, states, training=False)
            if index == prefix_length:
                return model._site_probabilities(hidden)
            previous_spin = tf.one_hot(sequence[:, index], 2, dtype=tf.float32)

    np.testing.assert_allclose(
        next_probability(first),
        next_probability(second),
        atol=1e-6,
    )


def test_every_mlp_branch_parameter_receives_gradient():
    model = build_model(MLP_ARM, 2, 121)
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    with tf.GradientTape() as tape:
        logp, logpsi = model.log_probsamps(configurations)
        weights = tf.cast(tf.range(1, 17), tf.float32)
        loss = tf.reduce_sum(weights * logp) + tf.reduce_sum(
            weights * tf.math.imag(logpsi)
        )
    gradients = tape.gradient(loss, model.trainable_variables)
    by_path = dict(
        zip((variable.path for variable in model.trainable_variables), gradients)
    )
    branch_paths = [
        variable.path for variable in model.cell.tkan_sub_layers[0].trainable_variables
    ]
    assert all(by_path[path] is not None for path in branch_paths)
    assert all(bool(tf.reduce_all(tf.math.is_finite(by_path[path]))) for path in branch_paths)
    assert all(float(tf.linalg.global_norm([by_path[path]])) > 0.0 for path in branch_paths)


def test_full_hamiltonian_and_one_vmc_update():
    _, model, _ = make_pair(seed=127)
    configurations = tf.constant(
        [[0, 1, 1, 0], [1, 0, 0, 1], [0, 0, 1, 1]],
        tf.float32,
    )
    _, logpsi = model.log_probsamps(configurations)
    hamiltonian = BarePeriodicHeisenbergHamiltonian(2)
    diagonal, off_diagonal, total, _, _ = hamiltonian.components(
        model,
        configurations,
        logpsi,
    )
    np.testing.assert_allclose(
        total,
        tf.complex(diagonal, tf.zeros_like(diagonal)) + off_diagonal,
    )
    optimizer = keras.optimizers.Adam(5e-4)
    outputs = make_train_step(model, hamiltonian, optimizer, 32)()
    assert all(bool(tf.reduce_all(tf.math.is_finite(value))) for value in outputs)


def test_protocol_has_both_rewards_and_no_chunk_or_fallback():
    for arm in (KAN_ARM, MLP_ARM):
        protocol = experiment_protocol(
            arm,
            {},
            {"all_shared_tensors_bitwise_equal": True},
        )
        assert protocol["training_diagonal_weight"] == 1.0
        assert protocol["training_off_diagonal_weight"] == 1.0
        assert protocol["gradient_clip"] is None
        assert protocol["probability_clipping"] is False
        assert protocol["chunking"] is False
        assert protocol["fallback"] is False
        assert protocol["samples_per_step"] == 100
        assert protocol["steps"] == 500
        assert protocol["learning_rate"] == 5e-4
    source = inspect.getsource(make_train_step)
    assert "centered_total" in source
    assert "clip_by_value" not in source
    assert "chunk" not in source
    assert len(periodic_square_bonds(10)) == 200


def test_provenance_source_paths_resolve():
    dependencies = run_experiment.source_dependencies()
    assert len(dependencies) == 9
    assert all(len(digest) == 64 for digest in dependencies.values())
