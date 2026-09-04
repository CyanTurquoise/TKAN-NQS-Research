"""Local verification of the provenance-locked upstream TKAN implementation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import keras
import numpy as np
import pytest
import tensorflow as tf

from tkan import TKAN


UPSTREAM_SOURCE_SHA256 = (
    "8e82d5655eb709e2b354c45ebc81f3c26d0f7a7a4a2bed486a6f7c0cf5ceaed5"
)


def test_vendored_model_is_exact_upstream_snapshot() -> None:
    source = Path(__file__).parents[1] / "tkan" / "tkan.py"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == UPSTREAM_SOURCE_SHA256


def test_sequence_and_runtime_state_shapes() -> None:
    keras.utils.set_random_seed(11)
    inputs = tf.random.normal((2, 6, 4))
    layer = TKAN(
        5,
        sub_kan_configs=[1, {"spline_order": 2, "grid_size": 4}],
        sub_kan_input_dim=4,
        sub_kan_output_dim=3,
        return_sequences=True,
        return_state=True,
        seed=19,
    )

    sequence, hidden, cell, branch_1, branch_2 = layer(inputs)

    assert sequence.shape == (2, 6, 5)
    assert hidden.shape == (2, 5)
    assert cell.shape == (2, 5)
    assert branch_1.shape == (2, 3)
    assert branch_2.shape == (2, 3)
    assert bool(tf.reduce_all(tf.math.is_finite(sequence)))


@pytest.mark.parametrize(
    "branch_config",
    [
        [None],
        [2],
        [{"spline_order": 2, "grid_size": 4}],
        ["relu"],
    ],
)
def test_all_upstream_branch_configuration_forms(branch_config: list[object]) -> None:
    keras.utils.set_random_seed(17)
    inputs = tf.random.normal((2, 4, 3))
    output = TKAN(4, sub_kan_configs=branch_config, seed=17)(inputs)

    assert output.shape == (2, 4)
    assert bool(tf.reduce_all(tf.math.is_finite(output)))


def test_history_changes_output_with_same_last_input() -> None:
    keras.utils.set_random_seed(23)
    common_last = tf.constant([[[0.2, -0.1, 0.4]]], dtype=tf.float32)
    history_a = tf.zeros((1, 4, 3), dtype=tf.float32)
    history_b = tf.ones((1, 4, 3), dtype=tf.float32)
    sequence_a = tf.concat([history_a, common_last], axis=1)
    sequence_b = tf.concat([history_b, common_last], axis=1)
    layer = TKAN(4, sub_kan_configs=[1, 2], seed=29)

    output_a = layer(sequence_a, training=False)
    output_b = layer(sequence_b, training=False)

    assert not np.allclose(output_a.numpy(), output_b.numpy())


def test_gradients_reach_tkan_and_kan_parameters() -> None:
    keras.utils.set_random_seed(31)
    inputs = tf.random.normal((3, 5, 4))
    layer = TKAN(
        6,
        sub_kan_configs=[
            {"spline_order": 1, "grid_size": 3},
            {"spline_order": 3, "grid_size": 5},
        ],
        return_sequences=True,
        seed=37,
    )

    with tf.GradientTape() as tape:
        output = layer(inputs, training=True)
        loss = tf.reduce_mean(tf.square(output))
    gradients = tape.gradient(loss, layer.trainable_variables)

    assert gradients
    assert all(gradient is not None for gradient in gradients)
    assert all(
        bool(tf.reduce_all(tf.math.is_finite(gradient)))
        for gradient in gradients
    )
    assert any(float(tf.linalg.global_norm([gradient])) > 0.0 for gradient in gradients)


def test_keras_save_load_round_trip(tmp_path: Path) -> None:
    keras.utils.set_random_seed(41)
    inputs = keras.Input(shape=(5, 3))
    outputs = TKAN(
        4,
        sub_kan_configs=[1, 2],
        return_sequences=True,
        seed=43,
    )(inputs)
    model = keras.Model(inputs, outputs)
    sample = tf.random.normal((2, 5, 3))
    expected = model(sample, training=False).numpy()
    model_path = tmp_path / "original_tkan.keras"

    model.save(model_path)
    restored = keras.models.load_model(model_path)
    actual = restored(sample, training=False).numpy()

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)
