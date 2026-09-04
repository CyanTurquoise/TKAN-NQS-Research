"""Protocol, VMC, checkpoint, B20k, and clean-import contracts."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from protocol import (
    CONNECTED_CONFIGURATIONS_PER_STEP,
    EXPECTED_EFFECTIVE_PARAMETER_COUNT,
    EXPECTED_RAW_PARAMETER_COUNT,
    LATTICE_SIZE,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources
from z2_model import FullZ2HalfBiasWinnerNQS


PROJECT = Path(__file__).resolve().parents[1]
PARENT_PROJECT = (
    PROJECT.parent
    / "Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def test_locked_sources_protocol_and_symmetry_flags():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert CONNECTED_CONFIGURATIONS_PER_STEP == 20_000
    sources = verified_sources()
    assert len(sources) == 14
    protocol = experiment_protocol(sources)
    assert protocol["raw_parameter_count"] == EXPECTED_RAW_PARAMETER_COUNT == 60_475
    assert protocol["effective_parameter_count"] == EXPECTED_EFFECTIVE_PARAMETER_COUNT == 30_241
    assert protocol["internal_global_spin_flip_z2"] is True
    assert protocol["symmetry"]["site_permutation"] is False
    assert protocol["symmetry"]["scope"] == "full_model"
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spatial_parity"] is False
    assert protocol["legacy_spin_parity"] is False
    assert protocol["spin_parity_orbit_averaging"] is False
    assert protocol["grid_update_steps"] == []
    assert protocol["chunking"] is False
    assert protocol["local_energy_batching"] == "all_samples_all_bonds"
    assert protocol["connected_configuration_shape_after_reshape"] == [
        20_000,
        100,
    ]


def test_raw_tensor_shapes_match_the_retained_parent():
    module_name = "locked_half_bias_parent_for_full_z2_contract"
    sys.path.insert(0, str(PARENT_PROJECT))
    try:
        spec = importlib.util.spec_from_file_location(
            module_name, PARENT_PROJECT / "forget_bias_model.py"
        )
        parent_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(parent_module)
    finally:
        sys.path.pop(0)

    parent = parent_module.build_model(2, 8, 101)
    z2_model = FullZ2HalfBiasWinnerNQS(2, 8, 101)
    parent_shapes = sorted(str(tuple(variable.shape)) for variable in parent.trainable_variables)
    z2_shapes = sorted(str(tuple(variable.shape)) for variable in z2_model.trainable_variables)
    assert parent.parameter_count == z2_model.raw_parameter_count == 2_635
    assert parent_shapes == z2_shapes


def test_one_finite_full_batch_update_preserves_full_z2():
    model = FullZ2HalfBiasWinnerNQS(2, 8, 101)
    optimizer = tf.keras.optimizers.Adam(5e-4)
    outputs = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
    states = all_binary_states(4)
    reference = model.log_probsamps(states)
    flipped = model.log_probsamps(1.0 - states)
    np.testing.assert_allclose(reference[0], flipped[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(reference[1], flipped[1], rtol=1e-5, atol=1e-5)


def test_heisenberg_uses_one_unpartitioned_b20000_call():
    class ShapeRecordingModel:
        def __init__(self):
            self.shapes = []

        def log_probsamps(self, samples):
            self.shapes.append(tuple(samples.shape))
            batch = tf.shape(samples)[0]
            zeros = tf.zeros((batch,), tf.float32)
            return zeros, tf.complex(zeros, zeros)

    model = ShapeRecordingModel()
    samples = tf.zeros((100, 100), tf.float32)
    original = tf.complex(tf.zeros((100,), tf.float32), tf.zeros((100,), tf.float32))
    energies = HeisenbergHamiltonian(10)(model, samples, original)
    assert energies.shape == (100,)
    assert model.shapes == [(20_000, 100)]


def test_b20000_scoring_checkpoint_restore_and_clean_import(tmp_path):
    model = FullZ2HalfBiasWinnerNQS(2, 8, 101)
    repeated = tf.zeros((20_000, 4), tf.float32)
    log_probability, log_psi = model.log_probsamps(repeated)
    assert log_probability.shape == (20_000,)
    assert log_psi.shape == (20_000,)
    assert np.all(np.isfinite(log_probability.numpy()))
    assert np.all(np.isfinite(log_psi.numpy()))

    optimizer = tf.keras.optimizers.Adam(5e-4)
    update = make_train_step(
        model,
        HeisenbergHamiltonian(2),
        optimizer,
        samples_per_step=4,
    )()
    assert all(np.all(np.isfinite(value.numpy())) for value in update)
    checkpoint_path = tf.train.Checkpoint(model=model, optimizer=optimizer).save(
        str(tmp_path / "model")
    )
    restored = FullZ2HalfBiasWinnerNQS(2, 8, 103)
    restored_optimizer = tf.keras.optimizers.Adam(5e-4)
    restored_optimizer.build(restored.trainable_variables)
    status = tf.train.Checkpoint(
        model=restored, optimizer=restored_optimizer
    ).restore(checkpoint_path)
    status.assert_consumed()
    states = all_binary_states(4)
    reference = model.log_probsamps(states)
    actual = restored.log_probsamps(states)
    np.testing.assert_array_equal(reference[0], actual[0])
    np.testing.assert_array_equal(reference[1], actual[1])

    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["TF_CPP_MIN_LOG_LEVEL"] = "3"
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(PROJECT)!r}); "
        "import z2_model; import protocol; import run_experiment; "
        "m=z2_model.build_model(2,8,101); "
        "print(m.raw_parameter_count,m.effective_parameter_count,"
        "protocol.experiment_protocol({})['internal_global_spin_flip_z2'])"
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
    assert completed.stdout.strip().endswith("2635 1321 True")

    runtime = "\n".join(
        (PROJECT / name).read_text()
        for name in ("z2_model.py", "protocol.py", "run_experiment.py")
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime
