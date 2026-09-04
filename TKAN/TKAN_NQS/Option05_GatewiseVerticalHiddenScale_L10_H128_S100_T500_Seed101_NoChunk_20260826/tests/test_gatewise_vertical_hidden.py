"""Focused contracts for the three gatewise ordinary-upper-hidden deltas."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from gatewise_vertical_hidden_model import (
    FORGET_BIAS_INITIAL_VALUE,
    GATE_ORDER,
    PROBABILITY_KERNEL_SCALE,
    GatewiseVerticalHiddenScaleNQS,
    build_model,
)
from protocol import (
    CONNECTED_CONFIGURATIONS_PER_STEP,
    EXPECTED_PARAMETER_COUNT,
    FORGET_BIAS_INITIAL_VALUE as PROTOCOL_FORGET_BIAS,
    LATTICE_SIZE,
    LEARNING_RATE,
    PARENT_LAST_10_ENERGY_PER_SITE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from run_experiment import (
    HeisenbergHamiltonian,
    make_train_step,
    verified_sources,
)


PROJECT = Path(__file__).resolve().parents[1]
PARENT_SOURCE = (
    PROJECT.parent
    / "Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
PARENT_SPEC = importlib.util.spec_from_file_location(
    "gatewise_test_half_bias_parent",
    PARENT_SOURCE / "forget_bias_model.py",
)
PARENT_MODELS = importlib.util.module_from_spec(PARENT_SPEC)
PARENT_SPEC.loader.exec_module(PARENT_MODELS)
HalfForgetBiasInitNQS = PARENT_MODELS.HalfForgetBiasInitNQS


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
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
        vertical_hidden = hidden_frontier[x]
        vertical_spin = spin_frontier[x]
        first_spin = first_spin_frontier[x]
        first_hidden = first_hidden_frontier[x]
        hidden, new_states = model.cell(
            model._horizontal_spin(tf.constant(index), previous_spin),
            model._mixed_states(states, vertical_hidden),
            vertical_spin,
            vertical_hidden,
            model._vertical_boundary_value(tf.constant(row), first_spin),
            model._vertical_boundary_value(tf.constant(row), first_hidden),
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


def test_locked_protocol_hashes_capacity_and_bare_contract():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert CONNECTED_CONFIGURATIONS_PER_STEP == 20_000
    assert PROBABILITY_KERNEL_SCALE == 0.12
    assert FORGET_BIAS_INITIAL_VALUE == 0.5
    assert PROTOCOL_FORGET_BIAS == 0.5
    assert GATE_ORDER == ("input", "forget", "candidate")
    assert PARENT_LAST_10_ENERGY_PER_SITE == -0.649488410949707
    sources = verified_sources()
    assert len(sources) == 25
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_parent"] == 3
    assert protocol["parameter_difference_vs_moss"] == 134
    assert protocol["isolated_change"]["trainable_parameters_added"] == 3
    assert protocol["isolated_change"]["delta_shape"] == [3]
    assert protocol["isolated_change"]["initial_gate_deltas"] == [0.0, 0.0, 0.0]
    assert protocol["isolated_change"]["zero_delta_initialization"] is True
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spin_parity"] is False
    assert protocol["global_spin_flip_z2"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    model = build_model()
    assert model.parameter_count == EXPECTED_PARAMETER_COUNT
    assert tuple(model.cell.main_upper_hidden_gate_deltas.shape) == (3,)
    np.testing.assert_array_equal(
        model.cell.main_upper_hidden_gate_deltas.numpy(),
        np.zeros((3,), np.float32),
    )


def test_zero_delta_parent_variables_wavefunction_and_samples_are_exact():
    parent = HalfForgetBiasInitNQS(2, 8, 101)
    variant = GatewiseVerticalHiddenScaleNQS(2, 8, 101)
    deltas = variant.cell.main_upper_hidden_gate_deltas
    variant_common = [
        variable
        for variable in variant.trainable_variables
        if variable is not deltas
    ]
    assert variant.parameter_count == parent.parameter_count + 3
    assert len(parent.trainable_variables) == len(variant_common)
    for parent_variable, variant_variable in zip(
        parent.trainable_variables, variant_common
    ):
        assert parent_variable.shape == variant_variable.shape
        np.testing.assert_allclose(
            parent_variable.numpy(),
            variant_variable.numpy(),
            rtol=0.0,
            atol=0.0,
        )
    np.testing.assert_allclose(
        variant.cell.bias[8:16].numpy(),
        np.full((8,), 0.5, np.float32),
        rtol=0.0,
        atol=0.0,
    )

    states = all_binary_states(4)
    parent_logp, parent_logpsi = parent.log_probsamps(states)
    variant_logp, variant_logpsi = variant.log_probsamps(states)
    np.testing.assert_allclose(
        parent_logp.numpy(), variant_logp.numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        parent_logpsi.numpy(), variant_logpsi.numpy(), rtol=0.0, atol=0.0
    )
    tf.random.set_seed(777)
    parent_samples = parent.sample(32)
    tf.random.set_seed(777)
    variant_samples = variant.sample(32)
    np.testing.assert_array_equal(
        parent_samples.numpy(), variant_samples.numpy()
    )


def test_exact_gate_blocks_gradients_and_single_cell_path_isolation():
    model = GatewiseVerticalHiddenScaleNQS(2, 4, 101)
    recurrent_kernel = (
        tf.reshape(tf.range(1, 49, dtype=tf.float32), (4, 12)) / 50.0
    )
    model.cell.recurrent_kernel.assign(recurrent_kernel)
    vertical_hidden = tf.constant(
        [[0.3, -0.2, 0.5, 0.7], [-0.4, 0.1, 0.6, -0.8]],
        tf.float32,
    )
    deltas = tf.constant([0.2, -0.3, 0.4], tf.float32)
    model.cell.main_upper_hidden_gate_deltas.assign(deltas)
    blocks = tf.split(recurrent_kernel, 3, axis=1)
    expected_blocks = [
        deltas[index] * tf.matmul(vertical_hidden, block)
        for index, block in enumerate(blocks)
    ]
    adjustment = model.cell._upper_hidden_gate_adjustment(vertical_hidden)
    np.testing.assert_allclose(
        adjustment.numpy(),
        tf.concat(expected_blocks, axis=1).numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    for index, actual_block in enumerate(tf.split(adjustment, 3, axis=1)):
        np.testing.assert_allclose(
            actual_block.numpy(),
            expected_blocks[index].numpy(),
            rtol=1e-6,
            atol=1e-6,
        )

    coefficients = tf.reshape(tf.range(1, 25, dtype=tf.float32), (2, 12))
    with tf.GradientTape() as tape:
        value = tf.reduce_sum(
            coefficients
            * model.cell._upper_hidden_gate_adjustment(vertical_hidden)
        )
    actual_gradient = tape.gradient(
        value, model.cell.main_upper_hidden_gate_deltas
    )
    coefficient_blocks = tf.split(coefficients, 3, axis=1)
    expected_gradient = tf.stack(
        [
            tf.reduce_sum(
                coefficient_blocks[index]
                * tf.matmul(vertical_hidden, block)
            )
            for index, block in enumerate(blocks)
        ]
    )
    np.testing.assert_allclose(
        actual_gradient.numpy(),
        expected_gradient.numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    assert np.all(np.isfinite(actual_gradient.numpy()))
    assert np.all(actual_gradient.numpy() != 0.0)

    batch_size = 2
    inputs = tf.constant([[1.0, 0.0], [0.0, 1.0]], tf.float32)
    states = [
        tf.ones_like(state) * np.float32((index + 1) / 10.0)
        for index, state in enumerate(model._zero_states(batch_size))
    ]
    vertical_spin = tf.constant([[0.0, 1.0], [1.0, 0.0]], tf.float32)
    boundary_spin = tf.constant([[1.0, 0.0], [0.0, 1.0]], tf.float32)
    boundary_hidden = tf.ones((batch_size, 4), tf.float32) * 0.25
    model.cell.main_upper_hidden_gate_deltas.assign(tf.zeros((3,), tf.float32))
    baseline = model.cell(
        inputs,
        states,
        vertical_spin,
        vertical_hidden,
        boundary_spin,
        boundary_hidden,
        training=False,
    )
    model.cell.main_upper_hidden_gate_deltas.assign(deltas)
    active = model.cell(
        inputs,
        states,
        vertical_spin,
        vertical_hidden,
        boundary_spin,
        boundary_hidden,
        training=False,
    )
    assert not np.allclose(baseline[0].numpy(), active[0].numpy())
    assert not np.allclose(baseline[1][1].numpy(), active[1][1].numpy())
    for baseline_branch, active_branch in zip(
        baseline[1][2:], active[1][2:]
    ):
        np.testing.assert_allclose(
            baseline_branch.numpy(),
            active_branch.numpy(),
            rtol=0.0,
            atol=0.0,
        )

    zero_upper = tf.zeros_like(vertical_hidden)
    zero_upper_active = model.cell(
        inputs,
        states,
        vertical_spin,
        zero_upper,
        boundary_spin,
        boundary_hidden,
        training=False,
    )
    model.cell.main_upper_hidden_gate_deltas.assign(tf.zeros((3,), tf.float32))
    zero_upper_baseline = model.cell(
        inputs,
        states,
        vertical_spin,
        zero_upper,
        boundary_spin,
        boundary_hidden,
        training=False,
    )
    for expected, actual in zip(
        zero_upper_baseline[1], zero_upper_active[1]
    ):
        np.testing.assert_allclose(
            expected.numpy(), actual.numpy(), rtol=0.0, atol=0.0
        )


def test_vertical_frontier_schedule_and_row_turn_duplication_are_preserved():
    model = GatewiseVerticalHiddenScaleNQS(3, 4, 101)
    samples = tf.zeros((1, 9), tf.int32)
    snake_samples = tf.gather(samples, model.scan_indices, axis=1)
    previous_spin = tf.zeros((1, 2), tf.float32)
    states = model._zero_states(1)
    hidden_frontier = [tf.zeros((1, 4), tf.float32) for _ in range(3)]
    spin_frontier = [tf.zeros((1, 2), tf.float32) for _ in range(3)]
    first_spin_frontier = [tf.zeros((1, 2), tf.float32) for _ in range(3)]
    first_hidden_frontier = [tf.zeros((1, 4), tf.float32) for _ in range(3)]
    last_hidden_at_x = [tf.zeros((1, 4), tf.float32) for _ in range(3)]

    for index in range(9):
        x = int(model._physical_x(tf.constant(index)).numpy())
        row = index // 3
        vertical_hidden = hidden_frontier[x]
        np.testing.assert_allclose(
            vertical_hidden.numpy(),
            last_hidden_at_x[x].numpy(),
            rtol=0.0,
            atol=0.0,
        )
        if row == 0:
            np.testing.assert_array_equal(
                vertical_hidden.numpy(), np.zeros((1, 4), np.float32)
            )
        mixed_states = model._mixed_states(states, vertical_hidden)
        if index == 3:
            np.testing.assert_allclose(
                states[0].numpy(),
                vertical_hidden.numpy(),
                rtol=0.0,
                atol=0.0,
            )
            np.testing.assert_allclose(
                mixed_states[0].numpy(),
                (2.0 * vertical_hidden).numpy(),
                rtol=0.0,
                atol=0.0,
            )
        vertical_spin = spin_frontier[x]
        first_spin = first_spin_frontier[x]
        first_hidden = first_hidden_frontier[x]
        hidden, new_states = model.cell(
            model._horizontal_spin(tf.constant(index), previous_spin),
            mixed_states,
            vertical_spin,
            vertical_hidden,
            model._vertical_boundary_value(tf.constant(row), first_spin),
            model._vertical_boundary_value(tf.constant(row), first_hidden),
            training=False,
        )
        hidden_frontier[x] = hidden
        last_hidden_at_x[x] = hidden
        spin = snake_samples[:, index]
        current_spin = tf.one_hot(spin, 2, dtype=tf.float32)
        if row == 0:
            first_spin_frontier[x] = current_spin
            first_hidden_frontier[x] = hidden
        spin_frontier[x] = current_spin
        previous_spin = current_spin
        states = new_states


def test_normalization_batch_permutation_and_future_prefix_causality():
    model = GatewiseVerticalHiddenScaleNQS(2, 8, 101)
    model.cell.main_upper_hidden_gate_deltas.assign(
        tf.constant([0.2, -0.1, 0.3], tf.float32)
    )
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
    np.testing.assert_allclose(
        logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6
    )
    permutation = tf.range(15, -1, -1)
    inverse = tf.argsort(permutation)
    permuted_logp, permuted_logpsi = model.log_probsamps(
        tf.gather(states, permutation)
    )
    np.testing.assert_allclose(
        logp.numpy(), tf.gather(permuted_logp, inverse).numpy(), atol=1e-6
    )
    np.testing.assert_allclose(
        logpsi.numpy(),
        tf.gather(permuted_logpsi, inverse).numpy(),
        atol=1e-6,
    )

    target_index = 2
    paired = np.zeros((2, 4), np.float32)
    future_physical_index = int(model.scan_indices[target_index + 1].numpy())
    paired[1, future_physical_index] = 1.0
    logits, phases = conditional_before_site(
        model, tf.constant(paired), target_index
    )
    np.testing.assert_allclose(
        logits[0].numpy(), logits[1].numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        phases[0].numpy(), phases[1].numpy(), rtol=0.0, atol=0.0
    )


def test_finite_update_full_batch_contract_b20000_and_checkpoint(tmp_path):
    model = GatewiseVerticalHiddenScaleNQS(2, 8, 101)
    deltas = model.cell.main_upper_hidden_gate_deltas
    optimizer = tf.keras.optimizers.Adam(5e-4)
    train_step = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )
    first = train_step()
    second = train_step()
    assert all(
        np.all(np.isfinite(value.numpy())) for value in (*first, *second)
    )
    assert np.any(deltas.numpy() != 0.0)

    repeated = tf.zeros((20_000, 4), tf.float32)
    large_logp, large_logpsi = model.log_probsamps(repeated)
    assert large_logp.shape == (20_000,)
    assert large_logpsi.shape == (20_000,)
    assert np.all(np.isfinite(large_logp.numpy()))
    assert np.all(np.isfinite(large_logpsi.numpy()))

    class RecordingModel:
        def __init__(self):
            self.calls = []

        def log_probsamps(self, samples):
            self.calls.append(tuple(samples.shape))
            batch = tf.shape(samples)[0]
            return (
                tf.zeros((batch,), tf.float32),
                tf.zeros((batch,), tf.complex64),
            )

    recording_model = RecordingModel()
    full_hamiltonian = HeisenbergHamiltonian(10)
    full_samples = tf.zeros((100, 100), tf.float32)
    full_original = tf.zeros((100,), tf.complex64)
    local_energies = full_hamiltonian(
        recording_model, full_samples, full_original
    )
    assert local_energies.shape == (100,)
    assert recording_model.calls == [(20_000, 100)]

    states = all_binary_states(4)
    expected_values = model.log_probsamps(states)
    expected_variables = [
        variable.numpy().copy() for variable in model.trainable_variables
    ]
    checkpoint_path = tf.train.Checkpoint(
        model=model, optimizer=optimizer
    ).save(str(tmp_path / "model"))
    restored_model = GatewiseVerticalHiddenScaleNQS(2, 8, 101)
    restored_optimizer = tf.keras.optimizers.Adam(5e-4)
    restored_optimizer.build(restored_model.trainable_variables)
    status = tf.train.Checkpoint(
        model=restored_model,
        optimizer=restored_optimizer,
    ).restore(checkpoint_path)
    status.assert_consumed()
    for expected, actual in zip(
        expected_variables, restored_model.trainable_variables
    ):
        np.testing.assert_allclose(
            expected, actual.numpy(), rtol=0.0, atol=0.0
        )
    restored_values = restored_model.log_probsamps(states)
    np.testing.assert_allclose(
        expected_values[0].numpy(),
        restored_values[0].numpy(),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        expected_values[1].numpy(),
        restored_values[1].numpy(),
        rtol=0.0,
        atol=0.0,
    )
    assert optimizer.iterations.numpy() == restored_optimizer.iterations.numpy()

    runtime = "\n".join(
        (PROJECT / filename).read_text()
        for filename in (
            "gatewise_vertical_hidden_model.py",
            "protocol.py",
            "run_experiment.py",
        )
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime


def test_clean_subprocess_model_runner_import_and_help():
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = "-1"
    imported = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import gatewise_vertical_hidden_model as m; "
                "import run_experiment; "
                "print('clean-import-ok', m.build_model(2,8,101).parameter_count)"
            ),
        ],
        cwd=PROJECT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert imported.returncode == 0, imported.stderr
    assert "clean-import-ok" in imported.stdout

    help_result = subprocess.run(
        [sys.executable, str(PROJECT / "run_experiment.py"), "--help"],
        cwd=PROJECT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0, help_result.stderr
    assert "--output" in help_result.stdout
    assert "--print-every" in help_result.stdout
