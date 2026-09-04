from pathlib import Path

import numpy as np
import tensorflow as tf

from model import DropInZ2EKANTKANNQS, FullyZ2EquivariantEKANTKANNQS
from physics import HeisenbergHamiltonian
from protocol import (
    ARM_CONFIGS,
    ARM_IDS,
    CONNECTED_CONFIGURATIONS_PER_STEP,
    EXPECTED_PARAMETER_COUNTS,
    GRID_UPDATE_STEPS,
    LATTICE_SIZE,
    LEARNING_RATE,
    MODEL_OPTION_ID,
    NUM_BONDS,
    SEEDS,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from run_experiment import load_locked_option05_class
from train import make_train_step, train_steps
from verify_sources import EXPECTED_EKAN_COMMIT, verified_source_manifest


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


def test_locked_protocol_values_and_arm_schedule():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 200
    assert LEARNING_RATE == 5e-4
    assert SEEDS == (101, 102, 103)
    assert ARM_IDS == (
        "baseline_option05",
        "dropin_z2_ekan",
        "full_z2_ekan",
    )
    assert NUM_BONDS == 200
    assert CONNECTED_CONFIGURATIONS_PER_STEP == 20_000
    assert EXPECTED_PARAMETER_COUNTS == {
        "baseline_option05": {"raw": 57_828, "effective": 57_828},
        "dropin_z2_ekan": {"raw": 57_608, "effective": 56_978},
        "full_z2_ekan": {"raw": 57_608, "effective": 28_804},
    }
    assert GRID_UPDATE_STEPS == ()
    assert ARM_CONFIGS["baseline_option05"]["grid_update_steps"] == ()
    assert ARM_CONFIGS["dropin_z2_ekan"]["grid_update_steps"] == ()
    assert ARM_CONFIGS["full_z2_ekan"]["grid_update_steps"] == ()
    assert ARM_CONFIGS["baseline_option05"]["grid_update_variant"] is None
    assert (
        ARM_CONFIGS["dropin_z2_ekan"]["grid_update_variant"]
        == "fixed_uniform_grid_no_training_updates"
    )

    protocol = experiment_protocol(
        arm_id="dropin_z2_ekan",
        seed=101,
        model_class="DropInZ2EKANTKANNQS",
        parameter_count=123,
        effective_parameter_count=100,
        source_dependencies={},
    )
    assert protocol["j1"] == 1.0
    assert protocol["j2"] == 0.0
    assert protocol["sample_calls_per_step"] == 1
    assert protocol["parameter_count"] == 123
    assert protocol["effective_parameter_count"] == 100
    assert protocol["local_energy_model_calls_per_step"] == 1
    assert protocol["connected_configuration_shape_after_reshape"] == [
        20_000,
        100,
    ]


def test_local_energy_uses_one_all_sample_all_bond_model_call():
    model = ShapeRecordingModel()
    samples = tf.zeros((TRAIN_SAMPLES, LATTICE_SIZE * LATTICE_SIZE), tf.float32)
    original = tf.zeros((TRAIN_SAMPLES,), tf.complex64)
    energies = HeisenbergHamiltonian(LATTICE_SIZE)(model, samples, original)
    assert model.calls == 1
    assert model.input_shape == (20_000, 100)
    assert tuple(energies.shape) == (100,)
    np.testing.assert_allclose(tf.math.real(energies).numpy(), 50.0)


def test_train_step_draws_once_returns_samples_and_clips_gradient():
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


def test_grid_update_reuses_the_current_training_samples():
    model = GradientProbe()
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.01)
    updated_with = []
    weights_at_update = []

    def record_update(samples):
        updated_with.append(samples.numpy())
        weights_at_update.append(float(model.weight.numpy()))

    rows = train_steps(
        model=model,
        hamiltonian=GradientProbeHamiltonian(),
        optimizer=optimizer,
        steps=2,
        samples_per_step=2,
        grid_update_steps=(1,),
        update_grids=record_update,
        report=lambda row: None,
    )
    assert int(model.sample_calls.numpy()) == 2
    assert [row["grid_updated"] for row in rows] == [True, False]
    assert len(updated_with) == 1
    np.testing.assert_array_equal(updated_with[0], [[0.0], [1.0]])
    np.testing.assert_allclose(weights_at_update, [-0.1], atol=1e-7)


def test_new_models_expose_the_option05_nqs_interface():
    for model_class in (
        DropInZ2EKANTKANNQS,
        FullyZ2EquivariantEKANTKANNQS,
    ):
        model = model_class(lattice_size=2, units=8, seed=101)
        samples = model.sample(2)
        log_probabilities, log_amplitudes = model.log_probsamps(samples)
        assert tuple(samples.shape) == (2, 4)
        assert tuple(log_probabilities.shape) == (2,)
        assert tuple(log_amplitudes.shape) == (2,)
        assert model.num_spins == 4
        assert model.parameter_count > 0
        assert model.trainable_variables
        model.update_grids_from_samples(samples)


def test_static_grid_vmc_remains_finite_across_multiple_updates():
    for model_class in (
        DropInZ2EKANTKANNQS,
        FullyZ2EquivariantEKANTKANNQS,
    ):
        model = model_class(lattice_size=2, units=8, seed=107)
        optimizer = tf.keras.optimizers.Adam(learning_rate=5e-4)
        step = make_train_step(
            model,
            HeisenbergHamiltonian(2),
            optimizer,
            samples_per_step=4,
        )
        for _ in range(3):
            values = step()
            assert all(
                bool(tf.reduce_all(tf.math.is_finite(value)))
                for value in values[:-1]
            )


def test_sources_are_locked_before_baseline_use():
    verified = verified_source_manifest()
    assert verified["official_implementation"]["commit"] == EXPECTED_EKAN_COMMIT
    assert len(verified["verified_local_files"]) == 7
    assert len(verified["verified_isolated_files"]) == 11
    baseline_class = load_locked_option05_class()
    baseline = baseline_class(
        lattice_size=2,
        option_id=MODEL_OPTION_ID,
        units=8,
        seed=101,
    )
    samples = baseline.sample(2)
    log_probabilities, log_amplitudes = baseline.log_probsamps(samples)
    assert tuple(samples.shape) == (2, 4)
    assert tuple(log_probabilities.shape) == (2,)
    assert tuple(log_amplitudes.shape) == (2,)


def test_runtime_sources_exclude_partitioned_evaluation_and_restart_paths():
    source = "\n".join(
        (PROJECT / name).read_text()
        for name in (
            "physics.py",
            "protocol.py",
            "run_experiment.py",
            "train.py",
        )
    ).lower()
    for forbidden in ("ch" + "unk", "re" + "try", "re" + "sume", "fall" + "back"):
        assert forbidden not in source


def test_analysis_declares_paired_small_sample_methods_and_figure_formats():
    source = (PROJECT / "analyze_results.py").read_text()
    assert "exact_sign_flip_pvalue" in source
    assert "exhaustive_bootstrap_mean_interval" in source
    assert "holm_adjust" in source
    assert '("pdf", "svg", "png")' in source
    assert "No normality-based test is used" in source
