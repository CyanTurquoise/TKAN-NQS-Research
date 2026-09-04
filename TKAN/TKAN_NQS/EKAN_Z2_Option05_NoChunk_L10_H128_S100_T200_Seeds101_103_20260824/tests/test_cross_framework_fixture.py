import os
import sys
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from ekan_tf import cox_de_boor_basis  # noqa: E402
from export_pytorch_reference import PINNED_COMMIT  # noqa: E402
from z2_ekan import Z2EKAN  # noqa: E402


FIXTURE = Path(
    os.environ.get(
        "EKAN_PYTORCH_FIXTURE",
        PROJECT / "reference-fixtures" / "pytorch_ekan_reference.npz",
    )
)


@pytest.fixture(scope="module")
def reference():
    return np.load(FIXTURE)


def assigned_model(reference):
    model = Z2EKAN(
        input_pairs=int(reference["input_pairs"]),
        output_pairs=int(reference["output_pairs"]),
        grid_size=int(reference["grid_size"]),
        spline_order=int(reference["spline_order"]),
        grid_eps=float(reference["grid_eps"]),
        seed=int(reference["seed"]),
    )
    model.build((None, 2 * int(reference["input_pairs"])))
    model.lift.raw_kernel.assign(reference["lift_weight_raw"].T)
    model.lift.raw_bias.assign(reference["lift_bias_raw"])
    model.layer.raw_kernel.assign(reference["layer_weight_raw_pre"])
    model.layer.raw_bias.assign(reference["layer_bias_raw"])
    model.layer.grid.assign(reference["grid_pre"])
    return model


def test_fixture_is_from_pinned_actual_author_workflow(reference):
    assert str(reference["author_commit"]) == PINNED_COMMIT
    assert reference["lift_bilinear_parameters"].size == 0
    assert reference["layer_bilinear_parameters"].size == 0


def test_tensorflow_matches_author_weights_activations_outputs_and_gradients(reference):
    model = assigned_model(reference)
    inputs = tf.constant(reference["inputs"])
    variables = (
        model.lift.raw_kernel,
        model.lift.raw_bias,
        model.layer.raw_kernel,
        model.layer.raw_bias,
    )

    np.testing.assert_allclose(
        tf.transpose(model.lift.projected_kernel()),
        reference["lift_weight_projected"],
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        model.lift.projected_bias(),
        reference["lift_bias_projected"],
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        tf.reshape(model.layer.projected_kernel(), (model.output_dim, -1)),
        reference["layer_weight_projected_pre"],
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        model.layer.projected_bias(),
        reference["layer_bias_projected"],
        rtol=0.0,
        atol=0.0,
    )

    with tf.GradientTape() as tape:
        tape.watch(inputs)
        outputs = model(inputs)
        loss = tf.reduce_sum(outputs * tf.constant(reference["loss_weights"]))
    input_gradient, *parameter_gradients = tape.gradient(
        loss, (inputs, *variables)
    )
    lifted = model.lift(inputs)
    splines = cox_de_boor_basis(
        lifted, model.grid, model.spline_order
    )
    activations = model.layer.basis_activations(lifted)

    np.testing.assert_allclose(lifted, reference["lifted"], atol=1e-6)
    np.testing.assert_allclose(splines, reference["spline_bases"], atol=1e-6)
    np.testing.assert_allclose(
        activations, reference["basis_activations"], atol=1e-6
    )
    np.testing.assert_allclose(outputs, reference["outputs_pre"], atol=1e-6)
    np.testing.assert_allclose(
        input_gradient, reference["input_gradient_pre"], atol=1e-6
    )
    np.testing.assert_allclose(
        tf.transpose(parameter_gradients[0]),
        reference["lift_weight_gradient_pre"],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        parameter_gradients[1], reference["lift_bias_gradient_pre"], atol=1e-6
    )
    np.testing.assert_allclose(
        parameter_gradients[2],
        reference["layer_weight_gradient_pre"],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        parameter_gradients[3],
        reference["layer_bias_gradient_pre"],
        atol=1e-6,
    )

    optimizer = tf.keras.optimizers.SGD(
        learning_rate=float(reference["sgd_learning_rate"])
    )
    optimizer.apply_gradients(zip(parameter_gradients, variables))
    outputs_post_sgd = model(inputs)
    np.testing.assert_allclose(
        tf.transpose(model.lift.raw_kernel),
        reference["lift_weight_raw_post_sgd"],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        model.lift.raw_bias, reference["lift_bias_raw_post_sgd"], atol=1e-6
    )
    np.testing.assert_allclose(
        model.layer.raw_kernel,
        reference["layer_weight_raw_post_sgd"],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        model.layer.raw_bias,
        reference["layer_bias_raw_post_sgd"],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        outputs_post_sgd, reference["outputs_post_sgd"], atol=2e-6
    )


def test_tensorflow_matches_pinned_official_grid_update(reference):
    model = assigned_model(reference)
    inputs = tf.constant(reference["inputs"])
    model.update_grid_from_samples_official(inputs)
    with tf.GradientTape() as tape:
        tape.watch(inputs)
        outputs = model(inputs)
        loss = tf.reduce_sum(outputs * tf.constant(reference["loss_weights"]))
    gradient = tape.gradient(loss, inputs)

    np.testing.assert_allclose(
        model.grid, reference["grid_post_official"], rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        tf.reshape(model.layer.raw_kernel, (model.output_dim, -1)),
        reference["layer_weight_raw_post_official"],
        rtol=2e-4,
        atol=2e-4,
    )
    np.testing.assert_allclose(
        tf.reshape(model.layer.projected_kernel(), (model.output_dim, -1)),
        reference["layer_weight_projected_post_official"],
        rtol=2e-4,
        atol=2e-4,
    )
    np.testing.assert_allclose(
        outputs, reference["outputs_post_official"], rtol=3e-4, atol=3e-4
    )
    np.testing.assert_allclose(
        gradient,
        reference["input_gradient_post_official"],
        rtol=3e-4,
        atol=3e-4,
    )
