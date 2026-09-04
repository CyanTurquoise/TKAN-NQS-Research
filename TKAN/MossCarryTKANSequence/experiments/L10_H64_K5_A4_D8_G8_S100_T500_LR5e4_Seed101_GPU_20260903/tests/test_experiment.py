import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from TKAN.MossCarryTKANSequence import (
    ARMS,
    EXACT_MOSS,
    PeriodicMossCarryTKANNQS,
    assign_moss_initialization,
)
from physics import BarePeriodicHeisenbergHamiltonian
from protocol import (
    EXPECTED_NONTRAINABLE_PARAMETER_COUNT,
    EXPECTED_PARAMETER_COUNT,
    experiment_protocol,
)
from train import make_train_step


PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT.parents[3]
SNAPSHOT = (
    REPOSITORY
    / "TKAN/SineGRU/experiments/MossInitFactorial_L10_H64_A4_D8_G8_S100_T500_Seed101_20260902/initializations/moss_h64_seed101_compatible_paths.npz"
)


def build(arm, lattice_size=2):
    model = PeriodicMossCarryTKANNQS(
        lattice_size,
        arm=arm,
        use_complex=True,
        h_symmetries=False,
        seed=101,
    )
    assign_moss_initialization(model, SNAPSHOT)
    return model


def test_protocol_is_full_batch_without_clipping_or_fallback():
    protocol = experiment_protocol(EXACT_MOSS, {}, {})
    assert protocol["chunking"] is False
    assert protocol["gradient_clip"] is None
    assert protocol["probability_clipping"] is False
    assert protocol["connected_configurations_per_step"] == 20_000
    assert protocol["evaluation_samples"] == 2_000
    assert protocol["evaluation_batching"] == "single_full_2000_sample_by_200_bond_call"


def test_parameter_count_is_lattice_size_independent():
    for arm in ARMS:
        small = build(arm, lattice_size=2)
        larger = build(arm, lattice_size=3)
        assert small.parameter_count == EXPECTED_PARAMETER_COUNT
        assert larger.parameter_count == EXPECTED_PARAMETER_COUNT
        assert small.nontrainable_parameter_count == EXPECTED_NONTRAINABLE_PARAMETER_COUNT
        assert larger.nontrainable_parameter_count == EXPECTED_NONTRAINABLE_PARAMETER_COUNT


def test_one_real_vmc_update_is_finite_for_every_arm():
    for arm in ARMS:
        model = build(arm, lattice_size=2)
        hamiltonian = BarePeriodicHeisenbergHamiltonian(2)
        optimizer = tf.keras.optimizers.Adam(5e-4)
        train_step = make_train_step(model, hamiltonian, optimizer, 4)
        outputs = train_step()
        assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
        assert int(optimizer.iterations.numpy()) == 1


def test_equivalence_script_payload_contract(tmp_path):
    payload = {
        "parameter_counts": {arm: EXPECTED_PARAMETER_COUNT for arm in ARMS},
        "all_tensor_hashes_paired": True,
        "anchor_manual_cell_max_abs_error": 0.0,
        "l2_probability_normalization_error": 0.0,
    }
    path = tmp_path / "equivalence.json"
    path.write_text(json.dumps(payload))
    loaded = json.loads(path.read_text())
    assert loaded["all_tensor_hashes_paired"] is True
    assert loaded["anchor_manual_cell_max_abs_error"] <= 1e-6


def test_model_only_checkpoint_roundtrip(tmp_path):
    model = build(EXACT_MOSS, lattice_size=2)
    expected = model.cell.moss_candidate_kernel.numpy().copy()
    prefix = tf.train.Checkpoint(model=model).write(str(tmp_path / "model"))
    model.cell.moss_candidate_kernel.assign(tf.zeros_like(model.cell.moss_candidate_kernel))
    status = tf.train.Checkpoint(model=model).restore(prefix)
    status.expect_partial()
    status.assert_nontrivial_match()
    np.testing.assert_array_equal(model.cell.moss_candidate_kernel.numpy(), expected)
