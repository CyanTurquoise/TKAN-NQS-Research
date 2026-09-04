"""Focused contracts for scalar plus centered-vector KAN cell-write beta."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from protocol import (
    CHECKPOINT_EVIDENCE,
    EXPECTED_PARAMETER_COUNT,
    EXPECTED_SOURCE_HASHES,
    LATTICE_SIZE,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources
from scalar_centered_cell_write_model import (
    HalfForgetBiasInitNQS,
    ScalarCenteredVectorKANCellWriteNQS,
    build_model,
)


PROJECT = Path(__file__).resolve().parents[1]
VECTOR_SOURCE = (
    PROJECT.parent
    / "Option05_VectorKANCellWriteScale_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
sys.path.insert(0, str(VECTOR_SOURCE))
from vector_cell_write_model import VectorKANCellWriteScaleNQS  # noqa: E402
sys.path.pop(0)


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


def weighted_loss(model, states, weights):
    logp, logpsi = model.log_probsamps(states)
    loss = tf.reduce_sum(weights * logp)
    loss += tf.reduce_sum(weights * tf.math.imag(logpsi))
    return loss


def test_protocol_parameter_contract_and_locked_controls():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert CHECKPOINT_EVIDENCE["parent_scalar_beta"] == 0.10609189420938492
    assert (
        CHECKPOINT_EVIDENCE["failed_vector_last_10_energy_per_site"]
        == -0.6482671279907226
    )
    sources = verified_sources()
    assert len(sources) == len(EXPECTED_SOURCE_HASHES) + 4
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_parent"] == 128
    assert protocol["parameter_difference_vs_failed_vector"] == 1
    assert protocol["parameter_difference_vs_moss"] == 259
    assert protocol["isolated_change"]["trainable_parameters_added"] == 128
    assert protocol["isolated_change"]["effective_beta_is_variable"] is False
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spin_parity"] is False
    assert protocol["global_spin_flip_z2"] is False
    assert protocol["chunking"] is False

    model = build_model()
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    scalar_variables = [
        variable
        for variable in model.trainable_variables
        if variable.path.endswith("/kan_cell_write_scale")
    ]
    deviation_variables = [
        variable
        for variable in model.trainable_variables
        if variable.path.endswith("/kan_cell_write_deviation")
    ]
    assert len(scalar_variables) == 1
    assert tuple(scalar_variables[0].shape) == ()
    assert len(deviation_variables) == 1
    assert tuple(deviation_variables[0].shape) == (128,)
    assert float(scalar_variables[0].numpy()) == 0.0
    np.testing.assert_array_equal(
        deviation_variables[0].numpy(), np.zeros((128,), np.float32)
    )
    assert not any(
        "effective_beta" in variable.path
        or "effective_kan_cell_write_scale" in variable.path
        for variable in model.variables
    )


def test_parent_weights_first_site_full_function_and_samples_are_exact():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = ScalarCenteredVectorKANCellWriteNQS(2, 8, 101)
    assert variant.parameter_count == parent.parameter_count + 8
    parent_by_path = {
        variable.path: variable for variable in parent.trainable_variables
    }
    variant_by_path = {
        variable.path: variable for variable in variant.trainable_variables
    }
    deviation_path = variant.cell.kan_cell_write_deviation.path
    assert set(parent_by_path) == set(variant_by_path) - {deviation_path}
    for path, parent_variable in parent_by_path.items():
        variant_variable = variant_by_path[path]
        assert parent_variable.shape == variant_variable.shape
        np.testing.assert_array_equal(
            parent_variable.numpy(), variant_variable.numpy()
        )
    np.testing.assert_array_equal(
        variant_by_path[deviation_path].numpy(), np.zeros((8,), np.float32)
    )
    np.testing.assert_array_equal(
        parent.cell.bias.numpy()[:8], variant.cell.bias.numpy()[:8]
    )
    np.testing.assert_array_equal(
        parent.cell.bias.numpy()[8:16], np.full((8,), 0.5, np.float32)
    )
    np.testing.assert_array_equal(
        parent.cell.bias.numpy()[8:16], variant.cell.bias.numpy()[8:16]
    )
    np.testing.assert_array_equal(
        parent.cell.bias.numpy()[16:], variant.cell.bias.numpy()[16:]
    )

    states = all_binary_states(4)
    first_parent = conditional_before_site(parent, states[:4], 0)
    first_variant = conditional_before_site(variant, states[:4], 0)
    np.testing.assert_array_equal(
        first_parent[0].numpy(), first_variant[0].numpy()
    )
    np.testing.assert_array_equal(
        first_parent[1].numpy(), first_variant[1].numpy()
    )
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


def test_effective_beta_algebra_invariance_recovery_and_jacobians():
    model = ScalarCenteredVectorKANCellWriteNQS(2, 8, 101)
    cell = model.cell
    args = cell_inputs()
    scalar_value = np.float32(0.125)
    deviation = np.asarray(
        [-0.5, -0.375, -0.25, -0.125, 0.0, 0.125, 0.25, 0.375],
        np.float32,
    )
    cell.kan_cell_write_scale.assign(scalar_value)
    cell.kan_cell_write_deviation.assign(deviation)
    effective = cell.effective_kan_cell_write_scale().numpy()
    np.testing.assert_allclose(np.mean(effective), scalar_value, atol=1e-7)
    outputs = cell(*args, training=False)
    cell.kan_cell_write_deviation.assign(deviation + np.float32(2.0))
    shifted_effective = cell.effective_kan_cell_write_scale().numpy()
    shifted_outputs = cell(*args, training=False)
    np.testing.assert_array_equal(effective, shifted_effective)
    np.testing.assert_array_equal(
        outputs[0].numpy(), shifted_outputs[0].numpy()
    )
    for expected_state, shifted_state in zip(outputs[1], shifted_outputs[1]):
        np.testing.assert_array_equal(
            expected_state.numpy(), shifted_state.numpy()
        )

    arbitrary = np.asarray(
        [-0.7, 0.1, 0.4, -0.3, 0.9, 0.2, -0.5, 0.6],
        np.float32,
    )
    cell.kan_cell_write_scale.assign(np.mean(arbitrary))
    cell.kan_cell_write_deviation.assign(arbitrary - np.mean(arbitrary))
    np.testing.assert_allclose(
        cell.effective_kan_cell_write_scale().numpy(), arbitrary, atol=1e-7
    )
    cell.kan_cell_write_scale.assign(np.float32(-0.27))
    cell.kan_cell_write_deviation.assign(tf.zeros((8,), tf.float32))
    np.testing.assert_array_equal(
        cell.effective_kan_cell_write_scale().numpy(),
        np.full((8,), -0.27, np.float32),
    )

    with tf.GradientTape(persistent=True) as tape:
        _, new_states = cell(*args, training=False)
        new_cell = new_states[1][0]
    scalar_jacobian = tape.jacobian(
        new_cell, cell.kan_cell_write_scale
    ).numpy()
    deviation_jacobian = tape.jacobian(
        new_cell, cell.kan_cell_write_deviation
    ).numpy()
    del tape
    input_gate, kan_logit = input_gate_and_kan_logit(cell, *args)
    write = (input_gate * tf.tanh(kan_logit)).numpy()[0]
    centering = np.eye(8, dtype=np.float32) - np.ones(
        (8, 8), np.float32
    ) / np.float32(8)
    np.testing.assert_allclose(
        scalar_jacobian, write, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        deviation_jacobian,
        np.diag(write) @ centering,
        rtol=1e-6,
        atol=1e-6,
    )


def test_gradient_decomposition_and_common_parent_gradients():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    free_vector = VectorKANCellWriteScaleNQS(2, 8, 101)
    structured = ScalarCenteredVectorKANCellWriteNQS(2, 8, 101)
    states = all_binary_states(4)
    weights = tf.linspace(-0.7, 0.9, 16)

    models = (parent, free_vector, structured)
    gradients = []
    for model in models:
        with tf.GradientTape() as tape:
            loss = weighted_loss(model, states, weights)
        model_gradients = tape.gradient(loss, model.trainable_variables)
        assert all(gradient is not None for gradient in model_gradients)
        assert all(
            np.all(np.isfinite(gradient.numpy()))
            for gradient in model_gradients
        )
        gradients.append(
            {
                variable.path: gradient
                for variable, gradient in zip(
                    model.trainable_variables, model_gradients
                )
            }
        )

    parent_map, free_map, structured_map = gradients
    beta_path = parent.cell.kan_cell_write_scale.path
    deviation_path = structured.cell.kan_cell_write_deviation.path
    free_beta = free_map[beta_path].numpy()
    np.testing.assert_allclose(
        structured_map[beta_path].numpy(),
        np.sum(free_beta),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        parent_map[beta_path].numpy(),
        structured_map[beta_path].numpy(),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        structured_map[deviation_path].numpy(),
        free_beta - np.mean(free_beta),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.sum(structured_map[deviation_path].numpy()),
        0.0,
        atol=1e-6,
    )
    assert np.any(structured_map[deviation_path].numpy() != 0.0)
    for path, parent_gradient in parent_map.items():
        if path == beta_path:
            continue
        np.testing.assert_allclose(
            parent_gradient.numpy(),
            structured_map[path].numpy(),
            rtol=1e-5,
            atol=1e-5,
        )


def test_normalization_batch_future_update_b20000_checkpoint_and_import(tmp_path):
    model = ScalarCenteredVectorKANCellWriteNQS(2, 8, 101)
    states = all_binary_states(4)
    logp, logpsi = model.log_probsamps(states)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(logp)).numpy(), 1.0, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        tf.math.real(logpsi).numpy(), (0.5 * logp).numpy(), atol=1e-6
    )
    singleton = model.log_probsamps(states[:1])
    np.testing.assert_allclose(
        logp[:1].numpy(), singleton[0].numpy(), atol=1e-6
    )
    np.testing.assert_allclose(
        logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6
    )
    permutation = tf.range(15, -1, -1)
    inverse = tf.argsort(permutation)
    permuted = model.log_probsamps(tf.gather(states, permutation))
    np.testing.assert_allclose(
        logp.numpy(), tf.gather(permuted[0], inverse).numpy(), atol=1e-6
    )
    np.testing.assert_allclose(
        logpsi.numpy(), tf.gather(permuted[1], inverse).numpy(), atol=1e-6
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

    initial_scalar = float(model.cell.kan_cell_write_scale.numpy())
    initial_deviation = model.cell.kan_cell_write_deviation.numpy().copy()
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert float(model.cell.kan_cell_write_scale.numpy()) != initial_scalar
    assert np.any(
        model.cell.kan_cell_write_deviation.numpy() != initial_deviation
    )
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
    restored = ScalarCenteredVectorKANCellWriteNQS(2, 8, 101)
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
        "import scalar_centered_cell_write_model; import run_experiment; "
        "m=scalar_centered_cell_write_model.build_model(10,128,101); "
        "print(m.parameter_count, "
        "tuple(m.cell.kan_cell_write_scale.shape), "
        "tuple(m.cell.kan_cell_write_deviation.shape), "
        "sum('effective_beta' in v.path for v in m.variables))"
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
    assert completed.stdout.strip().endswith("60603 () (128,) 0")

    runtime = "\n".join(
        (PROJECT / name).read_text()
        for name in (
            "scalar_centered_cell_write_model.py",
            "protocol.py",
            "run_experiment.py",
        )
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime
    assert "final_scalar_beta" in runtime
    assert "final_raw_deviation_statistics" in runtime
    assert "final_centered_deviation_statistics" in runtime
    assert "final_effective_beta_statistics" in runtime
