"""Literal Z(2) regular-representation specialization of TensorFlow EKAN."""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from ekan_tf import (
    EKANLayerTF,
    EKANLiftTF,
    PAPER_EQUATION_WORKFLOW,
    PINNED_OFFICIAL_WORKFLOW,
)


def swap_z2_pairs(values: tf.Tensor) -> tf.Tensor:
    """Apply the non-identity Z(2) action by swapping adjacent coordinates."""

    values = tf.convert_to_tensor(values)
    shape = tf.shape(values)
    paired = tf.reshape(values, tf.concat((shape[:-1], (-1, 2)), axis=0))
    return tf.reshape(tf.reverse(paired, axis=(-1,)), shape)


def project_z2_matrix(raw: tf.Tensor) -> tf.Tensor:
    """Project an input-major matrix onto Z(2) intertwiners.

    Both axes carry adjacent-pair regular representations.  Consequently every
    2-by-2 block of the result has the form ``[[a, b], [b, a]]``.
    """

    raw = tf.convert_to_tensor(raw)
    shape = tf.shape(raw)
    blocks = tf.reshape(raw, (shape[0] // 2, 2, shape[1] // 2, 2))
    projected = 0.5 * (blocks + tf.reverse(blocks, axis=(1, 3)))
    return tf.reshape(projected, shape)


def project_z2_bias(raw: tf.Tensor) -> tf.Tensor:
    """Project a bias by tying the two entries in each regular-rep pair."""

    raw = tf.convert_to_tensor(raw)
    pairs = tf.reshape(raw, (-1, 2))
    pair_mean = tf.reduce_mean(pairs, axis=1, keepdims=True)
    return tf.reshape(tf.repeat(pair_mean, repeats=2, axis=1), tf.shape(raw))


def _z2_actions(pair_count: int) -> np.ndarray:
    dimension = 2 * pair_count
    swap = np.eye(dimension, dtype=np.float32)[np.arange(dimension) ^ 1]
    return np.stack((np.eye(dimension, dtype=np.float32), swap), axis=0)


def _project_z2_kernel_tensor(raw: tf.Tensor) -> tf.Tensor:
    shape = tf.shape(raw)
    blocks = tf.reshape(raw, (shape[0], shape[1] // 2, 2, shape[2] // 2, 2))
    projected = 0.5 * (blocks + tf.reverse(blocks, axis=(2, 4)))
    return tf.reshape(projected, shape)


class Z2EKANLayer(EKANLayerTF):
    """EKAN layer whose inputs and outputs are sums of Z(2) regular reps."""

    def __init__(
        self,
        input_pairs: int,
        output_pairs: int,
        grid_size: int = 3,
        spline_order: int = 3,
        grid_eps: float = 1.0,
        seed: int = 0,
        name: str | None = None,
        dtype: tf.dtypes.DType = tf.float32,
    ) -> None:
        self.input_pairs = input_pairs
        self.output_pairs = output_pairs
        super().__init__(
            input_dim=2 * input_pairs,
            output_dim=2 * output_pairs,
            input_actions=_z2_actions(input_pairs),
            output_actions=_z2_actions(output_pairs),
            grid_size=grid_size,
            spline_order=spline_order,
            grid_eps=grid_eps,
            gate_indices=np.arange(2 * input_pairs),
            seed=seed,
            name=name,
            dtype=dtype,
        )

    def projected_kernel(self) -> tf.Tensor:
        raw = tf.reshape(
            self.raw_kernel, (self.output_dim, self.basis_count, self.input_dim)
        )
        input_major = tf.transpose(raw, (1, 2, 0))
        projected = _project_z2_kernel_tensor(input_major)
        return tf.transpose(projected, (2, 0, 1))

    def projected_bias(self) -> tf.Tensor:
        return project_z2_bias(self.raw_bias)

    def _refit_projected_kernel(
        self,
        inputs: tf.Tensor,
        target_linear_output: tf.Tensor,
    ) -> None:
        updated_activations = self.basis_activations(inputs)
        flat = tf.reshape(updated_activations, (tf.shape(inputs)[0], -1))
        fitted = tf.linalg.matmul(
            target_linear_output,
            tf.linalg.pinv(tf.transpose(flat)),
            transpose_a=True,
        )
        fitted = tf.reshape(
            fitted, (self.output_dim, self.basis_count, self.input_dim)
        )
        input_major = tf.transpose(fitted, (1, 2, 0))
        projected = _project_z2_kernel_tensor(input_major)
        self.raw_kernel.assign(
            tf.reshape(tf.transpose(projected, (2, 0, 1)), self.raw_kernel.shape)
        )

    def _refit_projected_kernel_safe(
        self,
        inputs: tf.Tensor,
        target_linear_output: tf.Tensor,
    ) -> None:
        updated_activations = tf.cast(self.basis_activations(inputs), tf.float64)
        flat = tf.reshape(updated_activations, (tf.shape(inputs)[0], -1))
        fitted = tf.linalg.matmul(
            tf.cast(target_linear_output, tf.float64),
            tf.linalg.pinv(tf.transpose(flat)),
            transpose_a=True,
        )
        fitted = tf.reshape(
            fitted, (self.output_dim, self.basis_count, self.input_dim)
        )
        input_major = tf.transpose(fitted, (1, 2, 0))
        projected = _project_z2_kernel_tensor(input_major)
        self.raw_kernel.assign(
            tf.reshape(
                tf.cast(tf.transpose(projected, (2, 0, 1)), self.raw_kernel.dtype),
                self.raw_kernel.shape,
            )
        )

    def update_grid_from_samples(self, inputs: tf.Tensor) -> None:
        """Z(2)-safe grid update with orbit closure, pair tying, and refit."""

        inputs = tf.cast(inputs, self.compute_dtype)
        orbit_inputs = tf.concat((inputs, swap_z2_pairs(inputs)), axis=0)
        target = self.linear_output(orbit_inputs)

        paired = tf.reshape(orbit_inputs, (-1, self.input_pairs, 2))
        pooled = tf.reshape(tf.transpose(paired, (1, 0, 2)), (self.input_pairs, -1))
        pair_grid = self._grid_from_gate_samples(tf.transpose(pooled))
        self.grid.assign(tf.repeat(pair_grid, repeats=2, axis=0))
        self._refit_projected_kernel_safe(orbit_inputs, target)


class Z2EKAN(tf.keras.layers.Layer):
    """Paper EKAN workflow specialized to adjacent-pair Z(2) regular reps.

    The lift maps ``2*input_pairs`` coordinates equivariantly to the same
    regular-representation space.  A single EKAN layer maps that space to
    ``2*output_pairs`` coordinates.  Permutation representations need no extra
    scalar gates, hence final gate removal is the identity for this model.
    """

    paper_workflow = PAPER_EQUATION_WORKFLOW
    official_workflow = PINNED_OFFICIAL_WORKFLOW
    official_bilinear_parameter_count = 0
    final_gate_count = 0

    def __init__(
        self,
        input_pairs: int = 2,
        output_pairs: int = 4,
        grid_size: int = 3,
        spline_order: int = 3,
        grid_eps: float = 1.0,
        seed: int = 0,
        name: str | None = None,
        dtype: tf.dtypes.DType = tf.float32,
    ) -> None:
        super().__init__(name=name, dtype=dtype)
        self.input_pairs = input_pairs
        self.output_pairs = output_pairs
        self.input_dim = 2 * input_pairs
        self.output_dim = 2 * output_pairs
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.grid_eps = grid_eps
        input_actions = _z2_actions(input_pairs)
        self.lift = EKANLiftTF(
            input_dim=self.input_dim,
            output_dim=self.input_dim,
            input_actions=input_actions,
            output_actions=input_actions,
            seed=seed,
            name="lift",
            dtype=dtype,
        )
        self.layer = Z2EKANLayer(
            input_pairs=input_pairs,
            output_pairs=output_pairs,
            grid_size=grid_size,
            spline_order=spline_order,
            grid_eps=grid_eps,
            seed=seed + 1,
            name="ekan_layer",
            dtype=dtype,
        )

    @property
    def grid(self) -> tf.Variable:
        return self.layer.grid

    def build(self, input_shape: tf.TensorShape) -> None:
        self.lift.build(input_shape)
        self.layer.build((None, self.input_dim))
        super().build(input_shape)

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        del training
        lifted = self.lift(inputs)
        output = self.layer(lifted)
        return output[:, : self.output_dim]

    def paper_equation_output(self, inputs: tf.Tensor) -> tf.Tensor:
        return self(inputs, training=False)

    def pinned_official_output(self, inputs: tf.Tensor) -> tf.Tensor:
        """Equal to the paper output because the official bilinear term is empty."""

        return self(inputs, training=False)

    def update_grid_from_samples_official(self, inputs: tf.Tensor) -> None:
        """Reproduce the author's update, including its coordinate-grid bug."""

        lifted = self.lift(inputs)
        self.layer.update_grid_from_samples_official(lifted)

    def update_grid_from_samples(self, inputs: tf.Tensor) -> None:
        """Use the orbit-closed, pair-tied Z(2)-safe update."""

        lifted = self.lift(inputs)
        self.layer.update_grid_from_samples(lifted)
