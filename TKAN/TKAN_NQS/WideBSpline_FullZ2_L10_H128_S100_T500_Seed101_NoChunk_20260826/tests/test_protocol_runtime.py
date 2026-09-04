"""Protocol, VMC, B20k, checkpoint, and clean-import contracts."""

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
from z2_bspline_model import FullZ2WideBSplineTKANNQS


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


def test_locked_sources_protocol_and_disabled_external_symmetries():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert CONNECTED_CONFIGURATIONS_PER_STEP == 20_000
    sources = verified_sources()
    assert len(sources) == 13
    protocol = experiment_protocol(sources)
    assert protocol["raw_parameter_count"] == EXPECTED_RAW_PARAMETER_COUNT == 57_388
    assert protocol["effective_parameter_count"] == EXPECTED_EFFECTIVE_PARAMETER_COUNT == 28_694
    assert protocol["model_option_id"] == "option_02_wide_spline"
    assert protocol["structural_config"]["spline_orders"] == [0, 1, 2, 3, 4]
    assert protocol["internal_global_spin_flip_z2"] is True
    assert protocol["symmetry"]["site_permutation"] is False
    assert protocol["apply_marshall_sign"] is False
    assert protocol["h_symmetries_u1"] is False
    assert protocol["l_symmetries_c4v"] is False
    assert protocol["spatial_parity"] is False
    assert protocol["legacy_spin_parity"] is False
    assert protocol["spin_parity_orbit_averaging"] is False
    assert protocol["grid_update_steps"] == []
    assert protocol["chunking"] is False
    assert protocol["connected_configuration_shape_after_reshape"] == [20_000, 100]


def test_one_finite_vmc_update_preserves_full_z2():
    model = FullZ2WideBSplineTKANNQS(2, 8, 101)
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


def test_heisenberg_constructs_one_unpartitioned_b20000_call():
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
    model = FullZ2WideBSplineTKANNQS(2, 8, 101)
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
    restored = FullZ2WideBSplineTKANNQS(2, 8, 103)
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
        "import z2_bspline_model; import protocol; import run_experiment; "
        "m=z2_bspline_model.build_model(2,8,101); "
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
    assert completed.stdout.strip().endswith("1948 974 True")

    runtime = "\n".join(
        (PROJECT / name).read_text()
        for name in ("z2_bspline_model.py", "protocol.py", "run_experiment.py")
    )
    assert "energy_sample_chunk" not in runtime
    assert "bond_chunk" not in runtime
