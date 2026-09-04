"""TensorFlow implementation of the equation-level EKAN workflow.

The paper separates an EKAN layer into gated basis functions followed by an
equivariant linear map.  The pinned author code (commit
``5608595e771131375499787d5d35533a1778e69a``) additionally applies a 0.1-scaled
bilinear residual after the lift and every EKAN layer.  That residual is not
part of the paper equations.  The literal Z(2) regular-representation model in
``z2_ekan.py`` has zero active bilinear parameters, so its paper-equation and
pinned-official forward maps coincide.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf


PAPER_EQUATION_WORKFLOW = "paper_equations"
PINNED_OFFICIAL_WORKFLOW = "official_5608595e"


def extend_grid(grid: tf.Tensor, spline_order: int) -> tf.Tensor:
    """Extend each knot grid by ``spline_order`` uniform knots per side."""

    grid = tf.convert_to_tensor(grid)
    step = (grid[:, -1] - grid[:, 0]) / tf.cast(tf.shape(grid)[1] - 1, grid.dtype)
    offsets = tf.cast(tf.range(spline_order, 0, -1), grid.dtype)
    left = grid[:, :1] - step[:, None] * offsets[None, :]
    offsets = tf.cast(tf.range(1, spline_order + 1), grid.dtype)
    right = grid[:, -1:] + step[:, None] * offsets[None, :]
    return tf.concat((left, grid, right), axis=1)


def cox_de_boor_basis(
    values: tf.Tensor,
    grid: tf.Tensor,
    spline_order: int,
) -> tf.Tensor:
    """Evaluate Cox--de Boor B-spline bases.

    Args:
        values: Tensor shaped ``[batch, features]``.
        grid: Unextended knots shaped ``[features, grid_size + 1]``.
        spline_order: Non-negative spline order.

    Returns:
        Tensor shaped ``[batch, features, grid_size + spline_order]``.
    """

    values = tf.convert_to_tensor(values)
    knots = extend_grid(tf.cast(grid, values.dtype), spline_order)
    x = values[:, :, None]
    basis = tf.cast(
        (x >= knots[None, :, :-1]) & (x < knots[None, :, 1:]),
        values.dtype,
    )
    for order in range(1, spline_order + 1):
        left_numerator = x - knots[None, :, : -(order + 1)]
        left_denominator = (
            knots[None, :, order:-1] - knots[None, :, : -(order + 1)]
        )
        right_numerator = knots[None, :, order + 1 :] - x
        right_denominator = (
            knots[None, :, order + 1 :] - knots[None, :, 1:-order]
        )
        basis = (
            left_numerator / left_denominator * basis[:, :, :-1]
            + right_numerator / right_denominator * basis[:, :, 1:]
        )
    return basis


def project_equivariant_matrix(
    raw: tf.Tensor,
    input_actions: tf.Tensor,
    output_actions: tf.Tensor,
) -> tf.Tensor:
    """Reynolds-project an input-major matrix for finite orthogonal actions."""

    raw = tf.convert_to_tensor(raw)
    input_actions = tf.cast(input_actions, raw.dtype)
    output_actions = tf.cast(output_actions, raw.dtype)
    orbit = tf.einsum("gij,jk,glk->gil", input_actions, raw, output_actions)
    return tf.reduce_mean(orbit, axis=0)


def project_equivariant_bias(raw: tf.Tensor, output_actions: tf.Tensor) -> tf.Tensor:
    """Reynolds-project a row-vector bias into the invariant output subspace."""

    raw = tf.convert_to_tensor(raw)
    output_actions = tf.cast(output_actions, raw.dtype)
    return tf.reduce_mean(tf.einsum("j,glj->gl", raw, output_actions), axis=0)


class EKANLiftTF(tf.keras.layers.Layer):
    """Paper lift: a projected equivariant affine map into gated features."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        input_actions: np.ndarray,
        output_actions: np.ndarray,
        seed: int = 0,
        name: str | None = None,
        dtype: tf.dtypes.DType = tf.float32,
    ) -> None:
        super().__init__(name=name, dtype=dtype)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self._input_actions_array = np.asarray(input_actions)
        self._output_actions_array = np.asarray(output_actions)
        self.seed = seed

    def build(self, input_shape: tf.TensorShape) -> None:
        self.raw_kernel = self.add_weight(
            name="raw_kernel",
            shape=(self.input_dim, self.output_dim),
            initializer=tf.keras.initializers.Orthogonal(seed=self.seed),
        )
        self.raw_bias = self.add_weight(
            name="raw_bias",
            shape=(self.output_dim,),
            initializer=tf.keras.initializers.RandomUniform(
                minval=-1.0 / np.sqrt(self.input_dim),
                maxval=1.0 / np.sqrt(self.input_dim),
                seed=self.seed + 1,
            ),
        )
        dtype = tf.as_dtype(self.compute_dtype)
        self.input_actions = tf.constant(self._input_actions_array, dtype=dtype)
        self.output_actions = tf.constant(self._output_actions_array, dtype=dtype)
        super().build(input_shape)

    def projected_kernel(self) -> tf.Tensor:
        return project_equivariant_matrix(
            self.raw_kernel, self.input_actions, self.output_actions
        )

    def projected_bias(self) -> tf.Tensor:
        return project_equivariant_bias(self.raw_bias, self.output_actions)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        inputs = tf.cast(inputs, self.compute_dtype)
        return tf.linalg.matmul(inputs, self.projected_kernel()) + self.projected_bias()


class EKANLayerTF(tf.keras.layers.Layer):
    """Gated B-spline/SiLU activation followed by a projected linear map.

    ``gate_indices[i]`` selects the scalar gate used by input feature ``i``.
    For permutation representations, every feature gates itself and the default
    ``range(input_dim)`` implements the paper's scalar/permutation case.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        input_actions: np.ndarray,
        output_actions: np.ndarray,
        grid_size: int = 3,
        spline_order: int = 3,
        grid_eps: float = 1.0,
        grid_range: tuple[float, float] = (-1.0, 1.0),
        gate_indices: np.ndarray | None = None,
        seed: int = 0,
        name: str | None = None,
        dtype: tf.dtypes.DType = tf.float32,
    ) -> None:
        super().__init__(name=name, dtype=dtype)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.grid_eps = grid_eps
        self.grid_range = grid_range
        self.basis_count = grid_size + spline_order + 1
        self._input_actions_array = np.asarray(input_actions)
        self._output_actions_array = np.asarray(output_actions)
        self.gate_indices = np.arange(input_dim) if gate_indices is None else np.asarray(gate_indices)
        self.unique_gate_indices, self.gate_inverse = np.unique(
            self.gate_indices, return_inverse=True
        )
        self.seed = seed

    def build(self, input_shape: tf.TensorShape) -> None:
        self.raw_kernel = self.add_weight(
            name="raw_kernel",
            shape=(self.output_dim, self.basis_count * self.input_dim),
            initializer=tf.keras.initializers.Orthogonal(seed=self.seed),
        )
        self.raw_bias = self.add_weight(
            name="raw_bias",
            shape=(self.output_dim,),
            initializer=tf.keras.initializers.RandomUniform(
                minval=-1.0 / np.sqrt(self.basis_count * self.input_dim),
                maxval=1.0 / np.sqrt(self.basis_count * self.input_dim),
                seed=self.seed + 1,
            ),
        )
        initial_grid = np.tile(
            np.linspace(
                self.grid_range[0], self.grid_range[1], self.grid_size + 1
            )[None, :],
            (len(self.unique_gate_indices), 1),
        )
        self.grid = self.add_weight(
            name="grid",
            shape=initial_grid.shape,
            initializer=tf.keras.initializers.Constant(initial_grid),
            trainable=False,
        )
        dtype = tf.as_dtype(self.compute_dtype)
        self.input_actions = tf.constant(self._input_actions_array, dtype=dtype)
        self.output_actions = tf.constant(self._output_actions_array, dtype=dtype)
        self._unique_gate_indices_tf = tf.constant(self.unique_gate_indices, tf.int32)
        self._gate_inverse_tf = tf.constant(self.gate_inverse, tf.int32)
        super().build(input_shape)

    def projected_kernel(self) -> tf.Tensor:
        raw = tf.reshape(
            self.raw_kernel, (self.output_dim, self.basis_count, self.input_dim)
        )
        raw_input_major = tf.transpose(raw, (1, 2, 0))
        orbit = tf.einsum(
            "gij,bjk,glk->gbil",
            self.input_actions,
            raw_input_major,
            self.output_actions,
        )
        projected = tf.reduce_mean(orbit, axis=0)
        return tf.transpose(projected, (2, 0, 1))

    def projected_bias(self) -> tf.Tensor:
        return project_equivariant_bias(self.raw_bias, self.output_actions)

    def basis_activations(
        self, inputs: tf.Tensor, grid: tf.Tensor | None = None
    ) -> tf.Tensor:
        """Return the paper activation tensor in author layout ``[B,K,I]``."""

        inputs = tf.cast(inputs, self.compute_dtype)
        grid = self.grid if grid is None else grid
        gate_values = tf.gather(inputs, self._unique_gate_indices_tf, axis=1)
        splines = cox_de_boor_basis(gate_values, grid, self.spline_order)
        silu = tf.nn.silu(gate_values)[:, :, None]
        gate_bases = tf.concat((splines, silu), axis=2)
        feature_bases = tf.gather(gate_bases, self._gate_inverse_tf, axis=1)
        gated = feature_bases * inputs[:, : self.input_dim, None]
        return tf.transpose(gated, (0, 2, 1))

    def linear_output(self, inputs: tf.Tensor) -> tf.Tensor:
        activations = self.basis_activations(inputs)
        return tf.einsum("bki,oki->bo", activations, self.projected_kernel())

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return self.linear_output(inputs) + self.projected_bias()

    def _grid_from_gate_samples(self, gate_samples: tf.Tensor) -> tf.Tensor:
        sorted_values = tf.sort(gate_samples, axis=0)
        batch = tf.shape(sorted_values)[0]
        interval_ids = tf.cast(
            tf.cast(batch, tf.float64)
            * tf.cast(tf.range(self.grid_size), tf.float64)
            / float(self.grid_size),
            tf.int32,
        )
        interval_ids = tf.concat((interval_ids, tf.reshape(batch - 1, (1,))), axis=0)
        adaptive = tf.transpose(tf.gather(sorted_values, interval_ids, axis=0))
        fractions = tf.linspace(
            tf.cast(0.0, adaptive.dtype),
            tf.cast(1.0, adaptive.dtype),
            self.grid_size + 1,
        )
        lower = adaptive[:, :1] - tf.cast(0.01, adaptive.dtype)
        span = adaptive[:, -1:] - adaptive[:, :1] + tf.cast(0.02, adaptive.dtype)
        uniform = lower + span * fractions[None, :]
        eps = tf.cast(self.grid_eps, adaptive.dtype)
        return eps * uniform + (tf.cast(1.0, adaptive.dtype) - eps) * adaptive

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
        orbit = tf.einsum(
            "gij,bjk,glk->gbil",
            self.input_actions,
            input_major,
            self.output_actions,
        )
        projected = tf.transpose(tf.reduce_mean(orbit, axis=0), (2, 0, 1))
        self.raw_kernel.assign(tf.reshape(projected, self.raw_kernel.shape))

    def update_grid_from_samples_official(self, inputs: tf.Tensor) -> None:
        """Reproduce the pinned author's coordinate-wise grid update."""

        inputs = tf.cast(inputs, self.compute_dtype)
        target = self.linear_output(inputs)
        gate_samples = tf.gather(inputs, self._unique_gate_indices_tf, axis=1)
        self.grid.assign(self._grid_from_gate_samples(gate_samples))
        self._refit_projected_kernel(inputs, target)

    def update_grid_from_samples(self, inputs: tf.Tensor) -> None:
        """Equation-level output-preserving update for the supplied samples."""

        self.update_grid_from_samples_official(inputs)


class EKANTF(tf.keras.layers.Layer):
    """Lift, stacked EKAN layers, and paper-specified final gate removal."""

    def __init__(
        self,
        lift: EKANLiftTF,
        layers: list[EKANLayerTF],
        final_output_dim: int,
        classify: bool = False,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.lift = lift
        self.ekan_layers = layers
        self.final_output_dim = final_output_dim
        self.classify = classify

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        values = self.lift(inputs)
        for layer in self.ekan_layers:
            values = layer(values)
        values = values[:, : self.final_output_dim]
        return tf.math.sigmoid(values) if self.classify else values

    def update_grid_from_samples(self, inputs: tf.Tensor) -> None:
        values = self.lift(inputs)
        for layer in self.ekan_layers:
            layer.update_grid_from_samples(values)
            values = layer(values)
