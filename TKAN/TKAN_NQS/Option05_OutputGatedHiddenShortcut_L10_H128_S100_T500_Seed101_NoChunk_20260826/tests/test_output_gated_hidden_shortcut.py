"""Focused contracts for the output-gated causal hidden shortcut."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from output_gated_hidden_shortcut_model import (
    HalfForgetBiasInitNQS,
    OutputGatedHiddenShortcutNQS,
    build_model,
)
from protocol import (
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


def output_gate(
    cell,
    inputs,
    states,
    vertical_spin,
    boundary_spin,
    boundary_hidden,
):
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
    return tf.sigmoid(kan_logit)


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


def test_protocol_and_parameter_contract():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    sources = verified_sources()
    assert len(sources) == len(EXPECTED_SOURCE_HASHES) + 4
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_parent"] == 1
    assert protocol["parameter_difference_vs_moss"] == 132
    assert protocol["isolated_change"]["trainable_parameters_added"] == 1
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spin_parity"] is False
    assert protocol["global_spin_flip_z2"] is False
    assert protocol["chunking"] is False

    model = build_model()
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    gamma_variables = [
        variable
        for variable in model.trainable_variables
        if variable.path.endswith("/hidden_shortcut_scale")
    ]
    assert len(gamma_variables) == 1
    assert tuple(gamma_variables[0].shape) == ()
    assert float(gamma_variables[0].numpy()) == 0.0


def test_parent_weights_initial_function_samples_and_arbitrary_gamma_first_site():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = OutputGatedHiddenShortcutNQS(2, 8, 101)
    assert variant.parameter_count == parent.parameter_count + 1
    parent_by_path = {
        variable.path: variable for variable in parent.trainable_variables
    }
    variant_by_path = {
        variable.path: variable for variable in variant.trainable_variables
    }
    gamma_path = variant.cell.hidden_shortcut_scale.path
    assert set(parent_by_path) == set(variant_by_path) - {gamma_path}
    for path, parent_variable in parent_by_path.items():
        np.testing.assert_array_equal(
            parent_variable.numpy(), variant_by_path[path].numpy()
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

    variant.cell.hidden_shortcut_scale.assign(4.0)
    zero_spin = tf.zeros((3, 2), tf.float32)
    zero_hidden = tf.zeros((3, 8), tf.float32)
    parent_first = parent.cell(
        zero_spin,
        parent._zero_states(3),
        zero_spin,
        zero_spin,
        zero_hidden,
        training=False,
    )
    variant_first = variant.cell(
        zero_spin,
        variant._zero_states(3),
        zero_spin,
        zero_spin,
        zero_hidden,
        training=False,
    )
    np.testing.assert_array_equal(
        parent_first[0].numpy(), variant_first[0].numpy()
    )
    for parent_state, variant_state in zip(
        parent_first[1], variant_first[1]
    ):
        np.testing.assert_array_equal(
            parent_state.numpy(), variant_state.numpy()
        )


def test_forced_equation_state_isolation_and_gamma_jacobian():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = OutputGatedHiddenShortcutNQS(2, 8, 101)
    gamma = np.float32(0.2)
    variant.cell.hidden_shortcut_scale.assign(gamma)
    args = cell_inputs()
    parent_hidden, parent_states = parent.cell(*args, training=False)
    hidden, states, main_hidden, shortcut_hidden = (
        variant.cell.call_with_hidden_components(*args, training=False)
    )
    gate = output_gate(variant.cell, *args)
    expected_shortcut = gate * gamma * args[1][0]
    np.testing.assert_allclose(
        main_hidden.numpy(), parent_hidden.numpy(), atol=1e-7
    )
    np.testing.assert_allclose(
        shortcut_hidden.numpy(), expected_shortcut.numpy(), atol=1e-7
    )
    np.testing.assert_allclose(
        hidden.numpy(),
        (parent_hidden + expected_shortcut).numpy(),
        atol=1e-7,
    )
    for parent_state, variant_state in zip(parent_states[1:], states[1:]):
        np.testing.assert_array_equal(
            parent_state.numpy(), variant_state.numpy()
        )

    with tf.GradientTape() as tape:
        jacobian_hidden, _ = variant.cell(*args, training=False)
        jacobian_hidden = jacobian_hidden[0]
    jacobian = tape.jacobian(
        jacobian_hidden, variant.cell.hidden_shortcut_scale
    ).numpy()
    np.testing.assert_allclose(
        jacobian,
        (gate * args[1][0]).numpy()[0],
        rtol=1e-6,
        atol=1e-6,
    )


def test_zero_gamma_common_gradients_match_and_gamma_gradient_is_nonzero():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = OutputGatedHiddenShortcutNQS(2, 8, 101)
    states = all_binary_states(4)
    weights = tf.linspace(-0.7, 0.9, 16)
    with tf.GradientTape() as parent_tape:
        parent_loss = weighted_loss(parent, states, weights)
    parent_gradients = parent_tape.gradient(
        parent_loss, parent.trainable_variables
    )
    with tf.GradientTape() as variant_tape:
        variant_loss = weighted_loss(variant, states, weights)
    variant_gradients = variant_tape.gradient(
        variant_loss, variant.trainable_variables
    )
    assert all(gradient is not None for gradient in parent_gradients)
    assert all(gradient is not None for gradient in variant_gradients)
    assert all(
        np.all(np.isfinite(gradient.numpy()))
        for gradient in variant_gradients
    )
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
    for path, parent_gradient in parent_map.items():
        np.testing.assert_allclose(
            parent_gradient.numpy(),
            variant_map[path].numpy(),
            rtol=1e-5,
            atol=1e-5,
        )
    gamma_gradient = variant_map[
        variant.cell.hidden_shortcut_scale.path
    ].numpy()
    assert np.isfinite(gamma_gradient)
    assert gamma_gradient != 0.0


def test_normalization_causality_diagnostics_update_b20000_checkpoint_import(tmp_path):
    model = OutputGatedHiddenShortcutNQS(2, 8, 101)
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

    diagnostic_samples = tf.zeros((5, 4), tf.float32)
    main_rms, shortcut_rms, ratio = model.hidden_shortcut_statistics(
        diagnostic_samples
    )
    assert float(main_rms.numpy()) > 0.0
    assert float(shortcut_rms.numpy()) == 0.0
    assert float(ratio.numpy()) == 0.0
    model.cell.hidden_shortcut_scale.assign(0.25)
    main_rms, shortcut_rms, ratio = model.hidden_shortcut_statistics(
        diagnostic_samples
    )
    assert float(shortcut_rms.numpy()) > 0.0
    assert np.isfinite(ratio.numpy())

    initial_gamma = float(model.cell.hidden_shortcut_scale.numpy())
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert float(model.cell.hidden_shortcut_scale.numpy()) != initial_gamma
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
    restored = OutputGatedHiddenShortcutNQS(2, 8, 101)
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
        "import output_gated_hidden_shortcut_model; import run_experiment; "
        "m=output_gated_hidden_shortcut_model.build_model(10,128,101); "
        "print(m.parameter_count, tuple(m.cell.hidden_shortcut_scale.shape))"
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
    assert completed.stdout.strip().endswith("60476 ()")

    runtime = "\n".join(
        (PROJECT / name).read_text()
        for name in (
            "output_gated_hidden_shortcut_model.py",
            "protocol.py",
            "run_experiment.py",
        )
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime
    assert "diagnostic_main_hidden_rms" in runtime
    assert "diagnostic_shortcut_hidden_rms" in runtime
    assert "diagnostic_shortcut_to_main_rms_ratio" in runtime
