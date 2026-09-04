"""Contracts for +0.5 forget bias with 0.10 probability initialization."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from interaction_model import (
    FORGET_BIAS_INITIAL_VALUE,
    PROBABILITY_KERNEL_SCALE,
    ForgetBiasHalfProbabilityInit010NQS,
    HalfForgetBiasInitNQS,
    build_model,
)
from protocol import (
    EXPECTED_PARAMETER_COUNT,
    HALF_FORGET_PARENT_LAST_10_ENERGY_PER_SITE,
    LATTICE_SIZE,
    LEARNING_RATE,
    MOSS_LAST_10_ENERGY_PER_SITE,
    PARENT_PROBABILITY_KERNEL_SCALE,
    SEED,
    STANDALONE_010_LAST_10_ENERGY_PER_SITE,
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
STANDALONE_SOURCE = (
    PROJECT.parent
    / "Option05_ProbabilityHeadInit_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
STANDALONE_SPEC = importlib.util.spec_from_file_location(
    "forget_half_interaction_standalone_010_models",
    STANDALONE_SOURCE / "init_models.py",
)
STANDALONE_MODELS = importlib.util.module_from_spec(STANDALONE_SPEC)
STANDALONE_SPEC.loader.exec_module(STANDALONE_MODELS)


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def standalone_010_model(lattice_size=2, units=8, seed=101):
    return STANDALONE_MODELS.ScaledProbabilityHeadInitNQS(
        lattice_size=lattice_size,
        units=units,
        seed=seed,
        kernel_scale=0.10,
    )


def test_locked_protocol_sources_count_and_both_parent_gates():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert PROBABILITY_KERNEL_SCALE == 0.10
    assert PARENT_PROBABILITY_KERNEL_SCALE == 0.12
    assert FORGET_BIAS_INITIAL_VALUE == 0.5
    assert HALF_FORGET_PARENT_LAST_10_ENERGY_PER_SITE == -0.649488410949707
    assert STANDALONE_010_LAST_10_ENERGY_PER_SITE == -0.6482215270996095
    assert MOSS_LAST_10_ENERGY_PER_SITE == -0.6533686981201171
    sources = verified_sources()
    assert len(sources) == 30
    protocol = experiment_protocol(sources)
    assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_moss"] == 131
    assert protocol["isolated_change"]["trainable_parameters_added"] == 0
    assert protocol["isolated_change"]["equations_changed"] is False
    assert protocol["isolated_change"]["baseline_scale"] == 0.12
    assert protocol["isolated_change"]["variant_scale"] == 0.10
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spin_parity"] is False
    assert protocol["global_spin_flip_z2"] is False
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert build_model().parameter_count == EXPECTED_PARAMETER_COUNT


def test_exact_factorial_initialization_changes_only_probability_kernel():
    parent_half = HalfForgetBiasInitNQS(2, 8, 101)
    standalone_010 = standalone_010_model()
    variant = ForgetBiasHalfProbabilityInit010NQS(2, 8, 101)
    assert variant.parameter_count == parent_half.parameter_count
    assert variant.parameter_count == standalone_010.parameter_count

    for parent_variable, variant_variable in zip(
        parent_half.cell.trainable_variables,
        variant.cell.trainable_variables,
    ):
        np.testing.assert_allclose(
            parent_variable.numpy(),
            variant_variable.numpy(),
            rtol=0.0,
            atol=0.0,
        )
    np.testing.assert_allclose(
        variant.cell.bias.numpy()[8:16],
        np.full((8,), 0.5, np.float32),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        parent_half.phase_head.kernel.numpy(),
        variant.phase_head.kernel.numpy(),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        parent_half.phase_head.bias.numpy(),
        variant.phase_head.bias.numpy(),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        parent_half.probability_head.bias.numpy(),
        variant.probability_head.bias.numpy(),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        standalone_010.probability_head.kernel.numpy(),
        variant.probability_head.kernel.numpy(),
        rtol=0.0,
        atol=0.0,
    )
    assert not np.array_equal(
        parent_half.probability_head.kernel.numpy(),
        variant.probability_head.kernel.numpy(),
    )


def test_normalization_batch_independence_and_permutation():
    model = ForgetBiasHalfProbabilityInit010NQS(2, 8, 101)
    states = all_binary_states(4)
    logp, logpsi = model.log_probsamps(states)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(logp)).numpy(),
        1.0,
        rtol=1e-5,
        atol=1e-5,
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


def test_full_batch_update_and_b20000_are_finite():
    model = ForgetBiasHalfProbabilityInit010NQS(2, 8, 101)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    repeated = tf.zeros((20_000, 4), tf.float32)
    logp, logpsi = model.log_probsamps(repeated)
    assert logp.shape == (20_000,)
    assert logpsi.shape == (20_000,)
    assert np.all(np.isfinite(logp.numpy()))
    assert np.all(np.isfinite(logpsi.numpy()))

    runtime = "\n".join(
        (PROJECT / name).read_text()
        for name in ("interaction_model.py", "protocol.py", "run_experiment.py")
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime


def test_clean_subprocess_import_and_help():
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = "-1"
    imported = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import interaction_model as m; import run_experiment; "
                "x=m.build_model(2,8,101); "
                "print('clean-import-ok', x.parameter_count)"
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
