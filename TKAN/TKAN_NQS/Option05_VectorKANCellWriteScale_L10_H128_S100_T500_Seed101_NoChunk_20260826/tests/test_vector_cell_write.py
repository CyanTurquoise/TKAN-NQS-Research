"""Focused contracts for per-channel signed KAN cell-write strength."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from protocol import (
    CHECKPOINT_EVIDENCE,
    EXPECTED_PARAMETER_COUNT,
    LATTICE_SIZE,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources
from vector_cell_write_model import (
    HalfForgetBiasInitNQS,
    VectorKANCellWriteScaleNQS,
    build_model,
)


PROJECT = Path(__file__).resolve().parents[1]


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def cell_inputs(units=8):
    inputs = tf.constant([[1.0, 0.0]], tf.float32)
    states = [
        tf.reshape(tf.linspace(-0.4, 0.3, units), (1, units)),
        tf.reshape(tf.linspace(0.2, 0.9, units), (1, units)),
        *[
            tf.reshape(tf.linspace(-0.2, 0.5, 8), (1, 8))
            for _ in range(5)
        ],
    ]
    vertical_spin = tf.constant([[0.0, 1.0]], tf.float32)
    boundary_spin = tf.constant([[1.0, 0.0]], tf.float32)
    boundary_hidden = tf.reshape(
        tf.linspace(0.1, 0.8, units), (1, units)
    )
    return inputs, states, vertical_spin, boundary_spin, boundary_hidden


def input_gate_and_kan_logit(
    cell,
    inputs,
    states,
    vertical_spin,
    boundary_spin,
    boundary_hidden,
):
    gates = (
        tf.matmul(inputs, cell.kernel)
        + tf.matmul(states[0], cell.recurrent_kernel)
        + cell.bias
    )
    input_gate = tf.sigmoid(tf.split(gates, 3, axis=1)[0])
    branch_outputs = []
    for index, (branch, branch_state) in enumerate(
        zip(cell.branches, states[2:])
    ):
        branch_input = tf.matmul(
            inputs, cell.sub_tkan_recurrent_kernel_inputs[index]
        )
        branch_input += tf.matmul(
            branch_state, cell.sub_tkan_recurrent_kernel_states[index]
        )
        branch_input += tf.matmul(
            states[0], cell.branch_hidden_context_kernel[index]
        )
        branch_input += tf.matmul(
            vertical_spin, cell.branch_vertical_spin_kernel[index]
        )
        branch_input += tf.matmul(
            boundary_spin, cell.branch_boundary_spin_kernel[index]
        )
        branch_input += cell.branch_vertical_wrap_hidden_scale[
            index
        ] * tf.matmul(
            boundary_hidden, cell.branch_hidden_context_kernel[index]
        )
        branch_outputs.append(branch(branch_input, training=False))
    flattened = tf.reshape(
        tf.transpose(tf.stack(branch_outputs, axis=0), perm=(1, 0, 2)),
        (
            tf.shape(inputs)[0],
            len(cell.branches) * cell.sub_kan_output_dim,
        ),
    )
    kan_logit = (
        tf.matmul(flattened, cell.aggregated_weight) + cell.aggregated_bias
    )
    return input_gate, kan_logit


def conditional_before_site(model, samples, target_index):
    samples = tf.cast(samples, tf.int32)
    snake_samples = tf.gather(samples, model.scan_indices, axis=1)
    batch_size = int(samples.shape[0])
    previous_spin = tf.zeros((batch_size, 2), tf.float32)
    states = model._zero_states(batch_size)
    hidden_frontier = [
        tf.zeros((batch_size, model.units), tf.float32)
        for _ in range(model.L)
    ]
    spin_frontier = [
        tf.zeros((batch_size, 2), tf.float32) for _ in range(model.L)
    ]
    first_spin_frontier = [
        tf.zeros((batch_size, 2), tf.float32) for _ in range(model.L)
    ]
    first_hidden_frontier = [
        tf.zeros((batch_size, model.units), tf.float32)
        for _ in range(model.L)
    ]
    for index in range(target_index + 1):
        x = int(model._physical_x(tf.constant(index)).numpy())
        row = index // model.L
        hidden, new_states = model.cell(
            model._horizontal_spin(tf.constant(index), previous_spin),
            [states[0] + hidden_frontier[x], *states[1:]],
            spin_frontier[x],
            model._vertical_boundary_value(
                tf.constant(row), first_spin_frontier[x]
            ),
            model._vertical_boundary_value(
                tf.constant(row), first_hidden_frontier[x]
            ),
            training=False,
        )
        hidden_frontier[x] = hidden
        if index == target_index:
            return model._site_logits(hidden), model._site_phases(hidden)
        spin = snake_samples[:, index]
        current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
        if row == 0:
            first_spin_frontier[x] = current_spin
            first_hidden_frontier[x] = hidden
        spin_frontier[x] = current_spin
        previous_spin = current_spin
        states = new_states
    raise AssertionError("target index was not reached")


def test_protocol_parameter_arithmetic_and_scalar_absence():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert CHECKPOINT_EVIDENCE["parent_scalar_beta"] == 0.10609189420938492
    sources = verified_sources()
    assert len(sources) == 22
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_parent"] == 127
    assert protocol["parameter_difference_vs_moss"] == 258
    assert protocol["isolated_change"]["scalar_parameter_removed"] == 1
    assert protocol["isolated_change"]["vector_parameters_added"] == 128
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spin_parity"] is False
    assert protocol["global_spin_flip_z2"] is False
    assert protocol["chunking"] is False
    model = build_model()
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    beta_variables = [
        variable
        for variable in model.trainable_variables
        if variable.path.endswith("/kan_cell_write_scale")
    ]
    assert len(beta_variables) == 1
    assert tuple(beta_variables[0].shape) == (128,)
    np.testing.assert_array_equal(
        beta_variables[0].numpy(), np.zeros((128,), np.float32)
    )


def test_common_weights_initial_function_and_samples_are_parent_exact():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = VectorKANCellWriteScaleNQS(2, 8, 101)
    assert variant.parameter_count == parent.parameter_count - 1 + 8
    parent_by_path = {variable.path: variable for variable in parent.trainable_variables}
    variant_by_path = {
        variable.path: variable for variable in variant.trainable_variables
    }
    assert set(parent_by_path) == set(variant_by_path)
    beta_path = parent.cell.kan_cell_write_scale.path
    for path, parent_variable in parent_by_path.items():
        variant_variable = variant_by_path[path]
        if path == beta_path:
            assert tuple(parent_variable.shape) == ()
            assert tuple(variant_variable.shape) == (8,)
            assert float(parent_variable.numpy()) == 0.0
            np.testing.assert_array_equal(
                variant_variable.numpy(), np.zeros((8,), np.float32)
            )
        else:
            assert parent_variable.shape == variant_variable.shape
            np.testing.assert_array_equal(
                parent_variable.numpy(), variant_variable.numpy()
            )
    states = all_binary_states(4)
    parent_values = parent.log_probsamps(states)
    variant_values = variant.log_probsamps(states)
    np.testing.assert_array_equal(
        parent_values[0].numpy(), variant_values[0].numpy()
    )
    np.testing.assert_array_equal(
        parent_values[1].numpy(), variant_values[1].numpy()
    )
    tf.random.set_seed(777)
    parent_samples = parent.sample(64)
    tf.random.set_seed(777)
    variant_samples = variant.sample(64)
    np.testing.assert_array_equal(
        parent_samples.numpy(), variant_samples.numpy()
    )


def test_uniform_vector_matches_scalar_and_channel_jacobian_is_diagonal():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = VectorKANCellWriteScaleNQS(2, 8, 101)
    beta_value = np.float32(0.13)
    parent.cell.kan_cell_write_scale.assign(beta_value)
    variant.cell.kan_cell_write_scale.assign(
        np.full((8,), beta_value, np.float32)
    )
    args = cell_inputs()
    parent_outputs = parent.cell(*args, training=False)
    variant_outputs = variant.cell(*args, training=False)
    np.testing.assert_allclose(
        parent_outputs[0].numpy(), variant_outputs[0].numpy(), atol=1e-7
    )
    for parent_state, variant_state in zip(
        parent_outputs[1], variant_outputs[1]
    ):
        np.testing.assert_allclose(
            parent_state.numpy(), variant_state.numpy(), atol=1e-7
        )

    variant.cell.kan_cell_write_scale.assign(tf.zeros((8,), tf.float32))
    with tf.GradientTape() as tape:
        _, new_states = variant.cell(*args, training=False)
        new_cell = new_states[1][0]
    jacobian = tape.jacobian(
        new_cell, variant.cell.kan_cell_write_scale
    ).numpy()
    input_gate, kan_logit = input_gate_and_kan_logit(
        variant.cell, *args
    )
    expected_diagonal = (
        input_gate * tf.tanh(kan_logit)
    ).numpy()[0]
    np.testing.assert_allclose(
        np.diag(jacobian), expected_diagonal, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        jacobian - np.diag(np.diag(jacobian)),
        np.zeros((8, 8), np.float32),
        rtol=0.0,
        atol=0.0,
    )

    one_channel = np.zeros((8,), np.float32)
    one_channel[3] = 0.2
    variant.cell.kan_cell_write_scale.assign(one_channel)
    _, changed_states = variant.cell(*args, training=False)
    variant.cell.kan_cell_write_scale.assign(tf.zeros((8,), tf.float32))
    _, baseline_states = variant.cell(*args, training=False)
    difference = changed_states[1].numpy() - baseline_states[1].numpy()
    nonzero_coordinates = np.flatnonzero(np.abs(difference[0]) > 1e-7)
    np.testing.assert_array_equal(nonzero_coordinates, np.asarray([3]))


def test_scalar_gradient_equals_vector_sum_and_common_gradients_match():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = VectorKANCellWriteScaleNQS(2, 8, 101)
    states = all_binary_states(4)
    weights = tf.linspace(-0.7, 0.9, 16)
    with tf.GradientTape() as parent_tape:
        parent_logp, parent_logpsi = parent.log_probsamps(states)
        parent_loss = tf.reduce_sum(weights * parent_logp)
        parent_loss += tf.reduce_sum(weights * tf.math.imag(parent_logpsi))
    parent_gradients = parent_tape.gradient(
        parent_loss, parent.trainable_variables
    )
    with tf.GradientTape() as variant_tape:
        variant_logp, variant_logpsi = variant.log_probsamps(states)
        variant_loss = tf.reduce_sum(weights * variant_logp)
        variant_loss += tf.reduce_sum(weights * tf.math.imag(variant_logpsi))
    variant_gradients = variant_tape.gradient(
        variant_loss, variant.trainable_variables
    )
    assert all(gradient is not None for gradient in parent_gradients)
    assert all(gradient is not None for gradient in variant_gradients)
    parent_map = {
        variable.path: gradient
        for variable, gradient in zip(
            parent.trainable_variables, parent_gradients
        )
    }
    variant_map = {
        variable.path: gradient
        for variable, gradient in zip(
            variant.trainable_variables, variant_gradients
        )
    }
    beta_path = parent.cell.kan_cell_write_scale.path
    np.testing.assert_allclose(
        parent_map[beta_path].numpy(),
        tf.reduce_sum(variant_map[beta_path]).numpy(),
        rtol=1e-5,
        atol=1e-5,
    )
    assert np.any(variant_map[beta_path].numpy() != 0.0)
    for path, parent_gradient in parent_map.items():
        if path == beta_path:
            continue
        np.testing.assert_allclose(
            parent_gradient.numpy(),
            variant_map[path].numpy(),
            rtol=1e-5,
            atol=1e-5,
        )


def test_normalization_batch_future_update_b20000_checkpoint_and_import(tmp_path):
    model = VectorKANCellWriteScaleNQS(2, 8, 101)
    states = all_binary_states(4)
    logp, logpsi = model.log_probsamps(states)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(logp)).numpy(), 1.0, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        tf.math.real(logpsi).numpy(), (0.5 * logp).numpy(), atol=1e-6
    )
    singleton = model.log_probsamps(states[:1])
    np.testing.assert_allclose(logp[:1].numpy(), singleton[0].numpy(), atol=1e-6)
    permutation = tf.range(15, -1, -1)
    inverse = tf.argsort(permutation)
    permuted = model.log_probsamps(tf.gather(states, permutation))
    np.testing.assert_allclose(
        logp.numpy(), tf.gather(permuted[0], inverse).numpy(), atol=1e-6
    )
    snake_a = tf.constant([[0, 1, 0, 0]], tf.int32)
    snake_b = tf.constant([[0, 1, 1, 1]], tf.int32)
    physical_a = tf.gather(snake_a, model.inverse_scan_indices, axis=1)
    physical_b = tf.gather(snake_b, model.inverse_scan_indices, axis=1)
    conditional_a = conditional_before_site(model, physical_a, 2)
    conditional_b = conditional_before_site(model, physical_b, 2)
    np.testing.assert_array_equal(
        conditional_a[0].numpy(), conditional_b[0].numpy()
    )
    np.testing.assert_array_equal(
        conditional_a[1].numpy(), conditional_b[1].numpy()
    )

    initial_beta = model.cell.kan_cell_write_scale.numpy().copy()
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert np.any(model.cell.kan_cell_write_scale.numpy() != initial_beta)
    assert all(
        np.all(np.isfinite(variable.numpy()))
        for variable in model.trainable_variables
    )
    repeated = tf.zeros((20_000, 4), tf.float32)
    large = model.log_probsamps(repeated)
    assert large[0].shape == (20_000,)
    assert large[1].shape == (20_000,)
    assert np.all(np.isfinite(large[0].numpy()))
    assert np.all(np.isfinite(large[1].numpy()))

    checkpoint_path = tf.train.Checkpoint(
        model=model, optimizer=optimizer
    ).save(str(tmp_path / "model"))
    restored = VectorKANCellWriteScaleNQS(2, 8, 101)
    restored_optimizer = tf.keras.optimizers.Adam(5e-4)
    restored_optimizer.build(restored.trainable_variables)
    status = tf.train.Checkpoint(
        model=restored, optimizer=restored_optimizer
    ).restore(checkpoint_path)
    status.assert_consumed()
    expected = model.log_probsamps(states)
    actual = restored.log_probsamps(states)
    np.testing.assert_array_equal(expected[0].numpy(), actual[0].numpy())
    np.testing.assert_array_equal(expected[1].numpy(), actual[1].numpy())

    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["TF_CPP_MIN_LOG_LEVEL"] = "3"
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(PROJECT)!r}); "
        "import vector_cell_write_model; import run_experiment; "
        "m=vector_cell_write_model.build_model(10,128,101); "
        "print(m.parameter_count, tuple(m.cell.kan_cell_write_scale.shape))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.stdout.strip().endswith("60602 (128,)")

    runtime = "\n".join(
        (PROJECT / name).read_text()
        for name in (
            "vector_cell_write_model.py",
            "protocol.py",
            "run_experiment.py",
        )
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime
