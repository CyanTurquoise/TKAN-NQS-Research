"""Focused contracts for complementary output-gate hidden carry."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from complementary_hidden_carry_model import (
    ComplementaryHiddenCarryNQS,
    HalfForgetBiasInitNQS,
    build_model,
)
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    EXPECTED_SOURCE_HASHES,
    FAILED_SHORTCUT_EVIDENCE,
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
FAILED_SOURCE = (
    PROJECT.parent
    / "Option05_OutputGatedHiddenShortcut_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
sys.path.insert(0, str(FAILED_SOURCE))
from output_gated_hidden_shortcut_model import (  # noqa: E402
    OutputGatedHiddenShortcutNQS,
)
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
    return (
        tf.constant([[1.0, 0.0]], tf.float32),
        [
            tf.reshape(tf.linspace(-0.4, 0.3, units), (1, units)),
            tf.reshape(tf.linspace(0.2, 0.9, units), (1, units)),
            *[
                tf.reshape(tf.linspace(-0.2, 0.5, 8), (1, 8))
                for _ in range(5)
            ],
        ],
        tf.constant([[0.0, 1.0]], tf.float32),
        tf.constant([[1.0, 0.0]], tf.float32),
        tf.reshape(tf.linspace(0.1, 0.8, units), (1, units)),
    )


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
    return tf.reduce_sum(weights * logp) + tf.reduce_sum(
        weights * tf.math.imag(logpsi)
    )


def test_protocol_and_parameter_contract():
    assert (LATTICE_SIZE, UNITS, TRAIN_SAMPLES, STEPS, SEED) == (
        10, 128, 100, 500, 101
    )
    assert LEARNING_RATE == 5e-4
    assert FAILED_SHORTCUT_EVIDENCE["final_gamma"] == 0.005326387006789446
    sources = verified_sources()
    assert len(sources) == len(EXPECTED_SOURCE_HASHES) + 4
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_parent"] == 1
    assert protocol["parameter_difference_vs_moss"] == 132
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spin_parity"] is False
    assert protocol["global_spin_flip_z2"] is False
    assert protocol["chunking"] is False
    model = build_model()
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    rho = [
        variable for variable in model.trainable_variables
        if variable.path.endswith("/complementary_hidden_carry_scale")
    ]
    assert len(rho) == 1
    assert tuple(rho[0].shape) == ()
    assert float(rho[0].numpy()) == 0.0


def test_parent_exactness_samples_and_arbitrary_rho_first_site():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = ComplementaryHiddenCarryNQS(2, 8, 101)
    parent_map = {v.path: v for v in parent.trainable_variables}
    variant_map = {v.path: v for v in variant.trainable_variables}
    rho_path = variant.cell.complementary_hidden_carry_scale.path
    assert set(parent_map) == set(variant_map) - {rho_path}
    for path, variable in parent_map.items():
        np.testing.assert_array_equal(
            variable.numpy(), variant_map[path].numpy()
        )
    states = all_binary_states(4)
    expected = parent.log_probsamps(states)
    actual = variant.log_probsamps(states)
    np.testing.assert_array_equal(expected[0].numpy(), actual[0].numpy())
    np.testing.assert_array_equal(expected[1].numpy(), actual[1].numpy())
    tf.random.set_seed(777)
    expected_samples = parent.sample(64)
    tf.random.set_seed(777)
    actual_samples = variant.sample(64)
    np.testing.assert_array_equal(
        expected_samples.numpy(), actual_samples.numpy()
    )

    variant.cell.complementary_hidden_carry_scale.assign(4.0)
    zero_spin = tf.zeros((3, 2), tf.float32)
    zero_hidden = tf.zeros((3, 8), tf.float32)
    expected_first = parent.cell(
        zero_spin, parent._zero_states(3), zero_spin, zero_spin,
        zero_hidden, training=False,
    )
    actual_first = variant.cell(
        zero_spin, variant._zero_states(3), zero_spin, zero_spin,
        zero_hidden, training=False,
    )
    np.testing.assert_array_equal(
        expected_first[0].numpy(), actual_first[0].numpy()
    )
    for expected_state, actual_state in zip(
        expected_first[1], actual_first[1]
    ):
        np.testing.assert_array_equal(
            expected_state.numpy(), actual_state.numpy()
        )


def test_forced_equation_state_isolation_and_cross_arm_jacobians():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    failed = OutputGatedHiddenShortcutNQS(2, 8, 101)
    variant = ComplementaryHiddenCarryNQS(2, 8, 101)
    args = cell_inputs()
    rho = np.float32(0.2)
    variant.cell.complementary_hidden_carry_scale.assign(rho)
    parent_hidden, parent_states = parent.cell(*args, training=False)
    hidden, states, main, carry, gate = (
        variant.cell.call_with_hidden_components(*args, training=False)
    )
    expected_carry = rho * (1.0 - gate) * args[1][0]
    np.testing.assert_allclose(main.numpy(), parent_hidden.numpy(), atol=1e-7)
    np.testing.assert_allclose(carry.numpy(), expected_carry.numpy(), atol=1e-7)
    np.testing.assert_allclose(
        hidden.numpy(), (parent_hidden + expected_carry).numpy(), atol=1e-7
    )
    for expected_state, actual_state in zip(parent_states[1:], states[1:]):
        np.testing.assert_array_equal(
            expected_state.numpy(), actual_state.numpy()
        )

    with tf.GradientTape() as failed_tape:
        failed_hidden, _ = failed.cell(*args, training=False)
        failed_hidden = failed_hidden[0]
    gamma_jacobian = failed_tape.jacobian(
        failed_hidden, failed.cell.hidden_shortcut_scale
    )
    with tf.GradientTape() as variant_tape:
        carry_hidden, _ = variant.cell(*args, training=False)
        carry_hidden = carry_hidden[0]
    rho_jacobian = variant_tape.jacobian(
        carry_hidden, variant.cell.complementary_hidden_carry_scale
    )
    np.testing.assert_allclose(
        rho_jacobian.numpy(),
        ((1.0 - gate) * args[1][0]).numpy()[0],
        rtol=1e-6, atol=1e-6,
    )
    np.testing.assert_allclose(
        (gamma_jacobian + rho_jacobian).numpy(),
        args[1][0].numpy()[0],
        rtol=1e-6, atol=1e-6,
    )


def test_zero_rho_common_gradients_match_and_rho_gradient_is_nonzero():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = ComplementaryHiddenCarryNQS(2, 8, 101)
    states = all_binary_states(4)
    weights = tf.linspace(-0.7, 0.9, 16)
    with tf.GradientTape() as tape:
        parent_loss = weighted_loss(parent, states, weights)
    parent_gradients = tape.gradient(parent_loss, parent.trainable_variables)
    with tf.GradientTape() as tape:
        variant_loss = weighted_loss(variant, states, weights)
    variant_gradients = tape.gradient(variant_loss, variant.trainable_variables)
    assert all(g is not None for g in parent_gradients)
    assert all(g is not None for g in variant_gradients)
    assert all(np.all(np.isfinite(g.numpy())) for g in variant_gradients)
    parent_map = dict(zip((v.path for v in parent.trainable_variables), parent_gradients))
    variant_map = dict(zip((v.path for v in variant.trainable_variables), variant_gradients))
    for path, gradient in parent_map.items():
        np.testing.assert_allclose(
            gradient.numpy(), variant_map[path].numpy(), rtol=1e-5, atol=1e-5
        )
    rho_gradient = variant_map[
        variant.cell.complementary_hidden_carry_scale.path
    ].numpy()
    assert np.isfinite(rho_gradient)
    assert rho_gradient != 0.0


def test_normalization_causality_diagnostics_update_b20000_checkpoint_import(tmp_path):
    model = ComplementaryHiddenCarryNQS(2, 8, 101)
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
    np.testing.assert_allclose(logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6)
    permutation = tf.range(15, -1, -1)
    inverse = tf.argsort(permutation)
    permuted = model.log_probsamps(tf.gather(states, permutation))
    np.testing.assert_allclose(logp.numpy(), tf.gather(permuted[0], inverse).numpy(), atol=1e-6)
    np.testing.assert_allclose(logpsi.numpy(), tf.gather(permuted[1], inverse).numpy(), atol=1e-6)
    snake_a = tf.constant([[0, 1, 0, 0]], tf.int32)
    snake_b = tf.constant([[0, 1, 1, 1]], tf.int32)
    physical_a = tf.gather(snake_a, model.inverse_scan_indices, axis=1)
    physical_b = tf.gather(snake_b, model.inverse_scan_indices, axis=1)
    cond_a = conditional_before_site(model, physical_a, 2)
    cond_b = conditional_before_site(model, physical_b, 2)
    np.testing.assert_array_equal(cond_a[0].numpy(), cond_b[0].numpy())
    np.testing.assert_array_equal(cond_a[1].numpy(), cond_b[1].numpy())

    diagnostic_samples = tf.zeros((5, 4), tf.float32)
    main, carry, ratio, gate_mean = model.hidden_carry_statistics(diagnostic_samples)
    assert float(main.numpy()) > 0.0
    assert float(carry.numpy()) == 0.0
    assert float(ratio.numpy()) == 0.0
    assert 0.0 < float(gate_mean.numpy()) < 1.0
    model.cell.complementary_hidden_carry_scale.assign(0.25)
    _, carry, ratio, _ = model.hidden_carry_statistics(diagnostic_samples)
    assert float(carry.numpy()) > 0.0
    assert np.isfinite(ratio.numpy())

    initial_rho = float(model.cell.complementary_hidden_carry_scale.numpy())
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model, HeisenbergHamiltonian(2), optimizer, samples_per_step=4
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    assert float(model.cell.complementary_hidden_carry_scale.numpy()) != initial_rho
    assert all(np.all(np.isfinite(v.numpy())) for v in model.trainable_variables)
    repeated = tf.zeros((20_000, 4), tf.float32)
    large = model.log_probsamps(repeated)
    assert large[0].shape == (20_000,)
    assert large[1].shape == (20_000,)
    assert np.all(np.isfinite(large[0].numpy()))
    assert np.all(np.isfinite(large[1].numpy()))

    checkpoint_path = tf.train.Checkpoint(model=model, optimizer=optimizer).save(
        str(tmp_path / "model")
    )
    restored = ComplementaryHiddenCarryNQS(2, 8, 101)
    restored_optimizer = tf.keras.optimizers.Adam(5e-4)
    restored_optimizer.build(restored.trainable_variables)
    status = tf.train.Checkpoint(model=restored, optimizer=restored_optimizer).restore(
        checkpoint_path
    )
    status.assert_consumed()
    expected = model.log_probsamps(states)
    actual = restored.log_probsamps(states)
    np.testing.assert_array_equal(expected[0].numpy(), actual[0].numpy())
    np.testing.assert_array_equal(expected[1].numpy(), actual[1].numpy())

    environment = os.environ.copy()
    environment.update({
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TF_CPP_MIN_LOG_LEVEL": "3",
    })
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(PROJECT)!r}); "
        "import complementary_hidden_carry_model; import run_experiment; "
        "m=complementary_hidden_carry_model.build_model(10,128,101); "
        "print(m.parameter_count, tuple(m.cell.complementary_hidden_carry_scale.shape))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=environment,
        check=True, capture_output=True, text=True, timeout=90,
    )
    assert completed.stdout.strip().endswith("60476 ()")
    runtime = "\n".join(
        (PROJECT / name).read_text()
        for name in (
            "complementary_hidden_carry_model.py", "protocol.py", "run_experiment.py"
        )
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime
    assert "diagnostic_output_gate_mean" in runtime
