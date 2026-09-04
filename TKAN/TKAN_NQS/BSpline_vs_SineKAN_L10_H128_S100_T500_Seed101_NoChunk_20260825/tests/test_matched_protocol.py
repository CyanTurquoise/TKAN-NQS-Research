"""Focused contracts for the matched B-spline and SineKAN run."""

import numpy as np
import tensorflow as tf

from protocol import (
    ARM_IDS,
    EXPECTED_PARAMETER_COUNTS,
    LATTICE_SIZE,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from run_arm import (
    HeisenbergHamiltonian,
    build_model,
    make_train_step,
    option_config,
    verified_sources,
)


def test_locked_protocol_and_source_hashes():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 500
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert len(verified_sources()) == 4


def test_models_are_capacity_matched_and_differ_in_branch_basis():
    observed = {}
    for arm_id in ARM_IDS:
        model = build_model(arm_id)
        observed[arm_id] = model.parameter_count
        assert model.parameter_count == EXPECTED_PARAMETER_COUNTS[arm_id]
        config = option_config(model.option_id)
        assert config["units"] == 128
        assert config["sub_kan_input_dim"] == 4
        assert config["sub_kan_output_dim"] == 8
        assert len(config["branch_specs"]) == 5
    assert all(
        branch["kind"] == "spline"
        for branch in option_config("option_02_wide_spline")["branch_specs"]
    )
    assert all(
        branch["kind"] == "sine"
        for branch in option_config("option_05_wide_sine")["branch_specs"]
    )
    assert observed["wide_sinekan"] - observed["wide_bspline"] == 440


def test_no_marshall_bare_model_contract():
    sources = verified_sources()
    for arm_id in ARM_IDS:
        model = build_model(arm_id)
        protocol = experiment_protocol(
            arm_id,
            option_config(model.option_id),
            model.parameter_count,
            sources,
        )
        assert protocol["apply_marshall_sign"] is False
        assert protocol["h_symmetries_u1"] is False
        assert protocol["l_symmetries_c4v"] is False
        assert protocol["spin_parity"] is False
        assert protocol["use_complex"] is True
        assert protocol["local_energy_batching"] == "all_samples_all_bonds"


def test_one_full_batch_update_is_finite_for_each_basis():
    for arm_id in ARM_IDS:
        model = build_model(arm_id, lattice_size=2, units=8, seed=101)
        samples = model.sample(4)
        log_probabilities, log_amplitudes = model.log_probsamps(samples)
        assert samples.shape == (4, 4)
        assert np.all(np.isfinite(log_probabilities.numpy()))
        assert np.all(np.isfinite(log_amplitudes.numpy()))
        hamiltonian = HeisenbergHamiltonian(2)
        optimizer = tf.keras.optimizers.Adam(5e-4)
        outputs = make_train_step(
            model,
            hamiltonian,
            optimizer,
            samples_per_step=4,
        )()
        assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
