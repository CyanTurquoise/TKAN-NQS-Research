from pathlib import Path

import numpy as np
import tensorflow as tf

from physics import HeisenbergHamiltonian
from protocol import (
    ARM_CONFIGS,
    ARM_IDS,
    CONNECTED_CONFIGURATIONS_PER_STEP,
    EXPECTED_PARAMETER_COUNTS,
    GRID_UPDATE_STEPS,
    LATTICE_SIZE,
    LEARNING_RATE,
    NUM_BONDS,
    SEEDS,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from run_experiment import build_model, load_locked_original_class
from train import make_train_step
from verify_sources import verified_source_manifest


PROJECT = Path(__file__).resolve().parents[1]


class ShapeRecordingModel:
    def __init__(self):
        self.calls = 0
        self.input_shape = None

    def log_probsamps(self, samples):
        self.calls += 1
        self.input_shape = tuple(samples.shape)
        batch_size = tf.shape(samples)[0]
        zeros = tf.zeros((batch_size,), tf.float32)
        return zeros, tf.complex(zeros, zeros)


class GradientProbe(tf.Module):
    def __init__(self):
        super().__init__()
        self.weight = tf.Variable(0.0)
        self.sample_calls = tf.Variable(0, dtype=tf.int32, trainable=False)
        self.num_spins = 1

    def sample(self, num_samples):
        self.sample_calls.assign_add(1)
        return tf.cast(tf.reshape(tf.range(num_samples), (-1, 1)), tf.float32)

    def log_probsamps(self, samples):
        values = self.weight * samples[:, 0]
        return values, tf.complex(values, tf.zeros_like(values))


class GradientProbeHamiltonian:
    def __call__(self, model, samples, original_log_amplitudes):
        values = tf.constant([0.0, 1000.0], tf.float32)
        return tf.complex(values, tf.zeros_like(values))


def test_locked_protocol_values_and_arm_order():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEEDS == (101, 102, 103)
    assert ARM_IDS == (
        "original_bspline_1branch",
        "z2_1branch_dropin",
        "z2_1branch_full",
        "z2_5branch_full",
        "z2_5branch_layernorm",
        "z2_5branch_pure_basis",
        "z2_5branch_marshall",
    )
    assert NUM_BONDS == 200
    assert CONNECTED_CONFIGURATIONS_PER_STEP == 20_000
    assert GRID_UPDATE_STEPS == ()
    assert EXPECTED_PARAMETER_COUNTS == {
        "original_bspline_1branch": {"raw": 51_250, "effective": 51_250},
        "z2_1branch_dropin": {"raw": 51_252, "effective": 51_234},
        "z2_1branch_full": {"raw": 51_252, "effective": 25_626},
        "z2_5branch_full": {"raw": 57_608, "effective": 28_804},
        "z2_5branch_layernorm": {"raw": 57_648, "effective": 28_824},
        "z2_5branch_pure_basis": {"raw": 57_608, "effective": 28_804},
        "z2_5branch_marshall": {"raw": 57_608, "effective": 28_804},
    }
    assert all(config["model_class"] for config in ARM_CONFIGS.values())

    protocol = experiment_protocol(
        arm_id="z2_5branch_full",
        seed=101,
        model_class="AblationZ2TKANNQS",
        parameter_count=57_608,
        effective_parameter_count=28_804,
        source_dependencies={},
    )
    assert protocol["j1"] == 1.0
    assert protocol["j2"] == 0.0
    assert protocol["sample_calls_per_step"] == 1
    assert protocol["local_energy_model_calls_per_step"] == 1
    assert protocol["connected_configuration_shape_after_reshape"] == [
        20_000,
        100,
    ]
    assert protocol["evaluation_performed"] is False


def test_local_energy_uses_one_all_sample_all_bond_model_call():
    model = ShapeRecordingModel()
    samples = tf.zeros((TRAIN_SAMPLES, LATTICE_SIZE * LATTICE_SIZE), tf.float32)
    original = tf.zeros((TRAIN_SAMPLES,), tf.complex64)
    energies = HeisenbergHamiltonian(LATTICE_SIZE)(model, samples, original)
    assert model.calls == 1
    assert model.input_shape == (20_000, 100)
    assert tuple(energies.shape) == (100,)
    np.testing.assert_allclose(tf.math.real(energies).numpy(), 50.0)


def test_train_step_draws_once_clips_gradient_and_records_update_norm():
    model = GradientProbe()
    optimizer = tf.keras.optimizers.SGD(learning_rate=1.0)
    values = make_train_step(
        model,
        GradientProbeHamiltonian(),
        optimizer,
        samples_per_step=2,
    )()
    assert int(model.sample_calls.numpy()) == 1
    np.testing.assert_array_equal(values[-1].numpy(), [[0.0], [1.0]])
    assert float(model.weight.numpy()) == -10.0
    assert float(values[7].numpy()) == 10.0
    assert float(values[9].numpy()) == 10.0


def test_all_constructor_contracts_and_production_parameter_counts():
    for arm_id in ARM_IDS:
        model = build_model(
            arm_id,
            seed=101,
            lattice_size=LATTICE_SIZE,
            units=UNITS,
        )
        effective = (
            model.parameter_count
            if arm_id == "original_bspline_1branch"
            else model.effective_parameter_count
        )
        assert model.parameter_count == EXPECTED_PARAMETER_COUNTS[arm_id]["raw"]
        assert effective == EXPECTED_PARAMETER_COUNTS[arm_id]["effective"]
        assert model.num_spins == 100
        assert model.trainable_variables
        tf.keras.backend.clear_session()


def test_every_arm_has_finite_multistep_lattice_two_updates():
    for arm_id in ARM_IDS:
        model = build_model(arm_id, seed=107, lattice_size=2, units=8)
        samples = model.sample(2)
        log_probabilities, log_amplitudes = model.log_probsamps(samples)
        assert tuple(samples.shape) == (2, 4)
        assert tuple(log_probabilities.shape) == (2,)
        assert tuple(log_amplitudes.shape) == (2,)

        optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
        step = make_train_step(
            model,
            HeisenbergHamiltonian(2),
            optimizer,
            samples_per_step=4,
        )
        update_norms = []
        for _ in range(2):
            values = step()
            assert all(
                bool(tf.reduce_all(tf.math.is_finite(value)))
                for value in values[:-1]
            )
            update_norms.append(float(values[9].numpy()))
        assert all(value > 0.0 for value in update_norms)
        assert all(
            bool(tf.reduce_all(tf.math.is_finite(variable.value)))
            for variable in model.trainable_variables
        )
        tf.keras.backend.clear_session()


def test_sources_are_locked_before_original_model_use():
    verified = verified_source_manifest()
    assert len(verified["verified_external_inputs"]) == 7
    assert len(verified["verified_isolated_runtime_files"]) == 7
    original_class = load_locked_original_class()
    model = original_class(lattice_size=2, units=8, seed=101)
    samples = model.sample(2)
    log_probabilities, log_amplitudes = model.log_probsamps(samples)
    assert tuple(samples.shape) == (2, 4)
    assert tuple(log_probabilities.shape) == (2,)
    assert tuple(log_amplitudes.shape) == (2,)


def test_runtime_sources_exclude_disallowed_execution_mechanisms():
    source = "\n".join(
        (PROJECT / name).read_text()
        for name in (
            "ablation_model.py",
            "physics.py",
            "protocol.py",
            "run_experiment.py",
            "train.py",
        )
    ).lower()
    disallowed = (
        "ch" + "unk",
        "part" + "ition",
        "re" + "try",
        "re" + "sume",
        "fall" + "back",
    )
    assert all(word not in source for word in disallowed)


def test_serial_launcher_uses_gpu_zero_and_exact_schedule():
    source = (PROJECT / "scripts" / "run_all_serial.sh").read_text()
    assert "CUDA_VISIBLE_DEVICES=0" in source
    positions = [source.index(arm_id) for arm_id in ARM_IDS]
    assert positions == sorted(positions)
    assert source.count('"$PROJECT_DIR/run_experiment.py"') == 1
