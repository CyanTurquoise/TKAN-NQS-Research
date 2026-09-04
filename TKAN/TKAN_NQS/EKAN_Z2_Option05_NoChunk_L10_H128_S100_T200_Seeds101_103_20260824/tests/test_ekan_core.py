import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from ekan_tf import EKANLayerTF, cox_de_boor_basis  # noqa: E402
from z2_ekan import (  # noqa: E402
    Z2EKAN,
    project_z2_bias,
    project_z2_matrix,
    swap_z2_pairs,
)


def asymmetric_samples():
    parameter = np.linspace(-1.35, 1.25, 12, dtype=np.float32)
    return tf.constant(
        np.stack(
            (
                parameter,
                0.31 + 0.42 * parameter + 0.17 * parameter**2,
                -0.18 + 0.63 * parameter - 0.11 * parameter**2,
                0.74 - 0.29 * parameter + 0.09 * parameter**3,
            ),
            axis=1,
        )
    )


def test_cox_de_boor_orders_have_expected_shape_and_partition():
    values = tf.constant(
        [[-0.83, -0.37], [-0.41, 0.12], [0.07, 0.44], [0.62, 0.81]],
        tf.float64,
    )
    grid = tf.constant([[-1.0, -0.5, 0.0, 0.5, 1.0]] * 2, tf.float64)
    for order in range(4):
        bases = cox_de_boor_basis(values, grid, order)
        assert bases.shape == (4, 2, 4 + order)
        np.testing.assert_allclose(
            tf.reduce_sum(bases, axis=2), np.ones((4, 2)), atol=1e-12
        )
        assert bool(tf.reduce_all(bases >= 0.0))


def test_z2_projectors_are_idempotent_and_have_intertwiner_structure():
    matrix = tf.random.stateless_normal((6, 8), seed=(11, 4))
    projected = project_z2_matrix(matrix)
    np.testing.assert_allclose(
        project_z2_matrix(projected), projected, rtol=0.0, atol=0.0
    )
    blocks = tf.reshape(projected, (3, 2, 4, 2))
    np.testing.assert_allclose(blocks[:, 0, :, 0], blocks[:, 1, :, 1])
    np.testing.assert_allclose(blocks[:, 0, :, 1], blocks[:, 1, :, 0])

    bias = tf.random.stateless_normal((8,), seed=(7, 13))
    projected_bias = project_z2_bias(bias)
    np.testing.assert_allclose(
        project_z2_bias(projected_bias), projected_bias, rtol=0.0, atol=0.0
    )
    paired_bias = tf.reshape(projected_bias, (4, 2))
    np.testing.assert_allclose(paired_bias[:, 0], paired_bias[:, 1])


def test_nonpermutation_odd_feature_uses_invariant_gate_and_is_equivariant():
    identity = np.eye(2, dtype=np.float64)
    sign_flip = np.diag((-1.0, 1.0))
    actions = np.stack((identity, sign_flip))
    layer = EKANLayerTF(
        input_dim=2,
        output_dim=2,
        input_actions=actions,
        output_actions=actions,
        grid_size=3,
        spline_order=3,
        gate_indices=np.array((2, 1)),
        seed=19,
        dtype=tf.float64,
    )
    layer.build((None, 3))
    inputs = tf.constant(
        [[0.8, -0.4, 0.2], [-1.1, 0.3, -0.6], [0.25, 0.7, 0.9]],
        tf.float64,
    )

    activations = layer.basis_activations(inputs)
    odd_gate_splines = cox_de_boor_basis(
        inputs[:, 2:3], layer.grid[1:2], layer.spline_order
    )[:, 0, :]
    odd_gate_factors = tf.concat(
        (odd_gate_splines, tf.nn.silu(inputs[:, 2:3])), axis=1
    )
    np.testing.assert_allclose(
        activations[:, :, 0],
        inputs[:, :1] * odd_gate_factors,
        rtol=0.0,
        atol=1e-12,
    )

    transformed_inputs = inputs * tf.constant((-1.0, 1.0, 1.0), tf.float64)
    expected_outputs = layer(inputs) * tf.constant((-1.0, 1.0), tf.float64)
    np.testing.assert_allclose(
        layer(transformed_inputs), expected_outputs, rtol=0.0, atol=1e-12
    )


def test_literal_z2_ekan_shape_equivariance_workflow_and_gradients():
    model = Z2EKAN(
        input_pairs=2,
        output_pairs=4,
        grid_size=3,
        spline_order=3,
        grid_eps=1.0,
        seed=23,
    )
    model.build((None, 4))
    inputs = asymmetric_samples()
    with tf.GradientTape() as tape:
        tape.watch(inputs)
        outputs = model(inputs, training=True)
        loss = tf.reduce_sum(outputs**2)
    input_gradient = tape.gradient(loss, inputs)

    assert outputs.shape == (12, 8)
    assert len(model.trainable_variables) == 4
    assert all(
        bool(tf.reduce_all(tf.math.is_finite(variable)))
        for variable in model.trainable_variables
    )
    assert bool(tf.reduce_all(tf.math.is_finite(input_gradient)))
    np.testing.assert_allclose(
        model(swap_z2_pairs(inputs)),
        swap_z2_pairs(outputs),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        model.paper_equation_output(inputs),
        model.pinned_official_output(inputs),
        rtol=0.0,
        atol=0.0,
    )
    assert model.official_bilinear_parameter_count == 0
    assert model.final_gate_count == 0


def test_official_grid_update_bug_and_z2_safe_update_contract():
    official = Z2EKAN(seed=31)
    safe = Z2EKAN(seed=31)
    official.build((None, 4))
    safe.build((None, 4))
    identity = tf.eye(4)
    official.lift.raw_kernel.assign(identity)
    official.lift.raw_bias.assign(tf.zeros(4))
    safe.set_weights(official.get_weights())
    inputs = asymmetric_samples()

    official.update_grid_from_samples_official(inputs)
    official_grid_difference = tf.reduce_max(
        tf.abs(official.grid[0::2] - official.grid[1::2])
    )
    official_equivariance_error = tf.reduce_max(
        tf.abs(
            official(swap_z2_pairs(inputs))
            - swap_z2_pairs(official(inputs))
        )
    )
    assert float(official_grid_difference) > 0.1
    assert float(official_equivariance_error) > 1e-4

    before = safe(inputs)
    before_swapped = safe(swap_z2_pairs(inputs))
    safe.update_grid_from_samples(inputs)
    np.testing.assert_allclose(safe.grid[0::2], safe.grid[1::2], atol=0.0)
    np.testing.assert_allclose(safe(inputs), before, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(
        safe(swap_z2_pairs(inputs)),
        before_swapped,
        rtol=2e-5,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        safe(swap_z2_pairs(inputs)),
        swap_z2_pairs(safe(inputs)),
        rtol=1e-6,
        atol=1e-6,
    )
