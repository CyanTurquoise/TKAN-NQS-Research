import hashlib
import itertools
import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from SineGRU import PeriodicSineGRUNQS
from initialization import (
    assign_moss_initialization,
    head_arrays,
    recurrent_arrays,
    sha256,
    sine_specific_arrays,
)
from physics import BarePeriodicHeisenbergHamiltonian
from protocol import (
    ARMS,
    ARM_CONFIGS,
    EXPECTED_PARAMETER_COUNT,
    MOSS_FULL,
    MOSS_HEADS,
    MOSS_RECURRENT,
    NATIVE_NATIVE,
    SEED,
)
from train import make_train_step


PROJECT = Path(__file__).resolve().parents[1]
SNAPSHOT = PROJECT / "initializations/moss_h64_seed101_compatible_paths.npz"
MANIFEST = PROJECT / "initializations/moss_h64_seed101_compatible_paths.json"
ORIGINAL_SINEGRU = PROJECT.parents[1]


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_arm(arm, lattice_size=2):
    keras.utils.set_random_seed(SEED)
    model = PeriodicSineGRUNQS(
        lattice_size,
        use_complex=True,
        h_symmetries=False,
        seed=SEED,
    )
    config = ARM_CONFIGS[arm]
    assign_moss_initialization(
        model,
        SNAPSHOT,
        config["recurrent_initialization"],
        config["head_initialization"],
    )
    return model


def assert_arrays_equal(left, right):
    assert left.keys() == right.keys()
    for name in left:
        np.testing.assert_array_equal(left[name], right[name])


def test_isolated_sinegru_source_is_byte_identical():
    for name in ("model.py", "nqs.py", "__init__.py"):
        assert file_sha256(PROJECT / "source/SineGRU" / name) == file_sha256(
            ORIGINAL_SINEGRU / name
        )


def test_snapshot_is_untrained_original_moss_initialization():
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["snapshot_sha256"] == sha256(SNAPSHOT)
    assert manifest["checkpoint_loaded"] is False
    assert manifest["optimizer_updates_before_snapshot"] == 0
    assert manifest["candidate_update_kernel_exact_equal"] is True
    assert manifest["candidate_update_bias_exact_equal"] is True
    with np.load(SNAPSHOT) as data:
        assert data["candidate_hidden_kernel"].shape == (256, 64)
        assert data["update_hidden_kernel"].shape == (256, 64)
        assert data["merge_kernel"].shape == (256, 64)
        assert data["amplitude_kernel"].shape == (64, 2)
        assert data["phase_kernel"].shape == (64, 2)
        np.testing.assert_array_equal(
            data["candidate_hidden_kernel"],
            data["update_hidden_kernel"],
        )
        np.testing.assert_array_equal(
            data["candidate_bias"],
            data["update_bias"],
        )


def test_four_arms_are_exactly_paired():
    models = {arm: build_arm(arm) for arm in ARMS}
    assert {model.parameter_count for model in models.values()} == {
        EXPECTED_PARAMETER_COUNT
    }

    native_native_recurrent = recurrent_arrays(models[NATIVE_NATIVE])
    moss_heads_recurrent = recurrent_arrays(models[MOSS_HEADS])
    assert_arrays_equal(native_native_recurrent, moss_heads_recurrent)

    moss_recurrent_only = recurrent_arrays(models[MOSS_RECURRENT])
    moss_full_recurrent = recurrent_arrays(models[MOSS_FULL])
    assert_arrays_equal(moss_recurrent_only, moss_full_recurrent)

    native_native_heads = head_arrays(models[NATIVE_NATIVE])
    moss_recurrent_native_heads = head_arrays(models[MOSS_RECURRENT])
    assert_arrays_equal(native_native_heads, moss_recurrent_native_heads)

    native_recurrent_moss_heads = head_arrays(models[MOSS_HEADS])
    moss_full_heads = head_arrays(models[MOSS_FULL])
    assert_arrays_equal(native_recurrent_moss_heads, moss_full_heads)

    assert not np.array_equal(
        native_native_recurrent["candidate_hidden_kernel"],
        moss_recurrent_only["candidate_hidden_kernel"],
    )
    assert not np.array_equal(
        native_native_heads["amplitude_kernel"],
        native_recurrent_moss_heads["amplitude_kernel"],
    )
    for arm in ARMS[1:]:
        assert_arrays_equal(
            sine_specific_arrays(models[NATIVE_NATIVE]),
            sine_specific_arrays(models[arm]),
        )


def test_moss_recurrent_mapping_is_exact():
    model = build_arm(MOSS_RECURRENT)
    mapped = recurrent_arrays(model)
    with np.load(SNAPSHOT) as data:
        for name, value in mapped.items():
            np.testing.assert_array_equal(value, data[name])


def test_all_arms_preserve_normalized_causal_nqs_interface():
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    for arm in ARMS:
        model = build_arm(arm)
        samples = model.sample(8)
        logp, logpsi = model.log_probsamps(
            configurations,
            symmetrize=False,
            parity=False,
        )
        assert samples.shape == (8, 4)
        assert logp.shape == (16,)
        assert logpsi.shape == (16,)
        assert bool(tf.reduce_all(tf.math.is_finite(logp)))
        assert bool(tf.reduce_all(tf.math.is_finite(tf.math.real(logpsi))))
        assert bool(tf.reduce_all(tf.math.is_finite(tf.math.imag(logpsi))))
        np.testing.assert_allclose(
            tf.reduce_sum(tf.exp(logp)),
            1.0,
            rtol=1e-5,
            atol=1e-5,
        )


def test_one_vmc_update_is_finite_for_all_arms():
    for arm in ARMS:
        model = build_arm(arm)
        optimizer = keras.optimizers.Adam(5e-4)
        hamiltonian = BarePeriodicHeisenbergHamiltonian(2)
        train_step = make_train_step(model, hamiltonian, optimizer, 4)
        outputs = train_step()
        for value in outputs:
            assert bool(tf.reduce_all(tf.math.is_finite(value)))


def test_protocol_is_complete_factorial():
    assert ARM_CONFIGS[NATIVE_NATIVE] == {
        "recurrent_initialization": "native",
        "head_initialization": "native",
        "factorial_role": "native SineGRU control",
    }
    assert ARM_CONFIGS[MOSS_RECURRENT][
        "recurrent_initialization"
    ] == "moss"
    assert ARM_CONFIGS[MOSS_HEADS]["head_initialization"] == "moss"
    assert ARM_CONFIGS[MOSS_FULL] == {
        "recurrent_initialization": "moss",
        "head_initialization": "moss",
        "factorial_role": "full Moss-compatible initialization package",
    }
