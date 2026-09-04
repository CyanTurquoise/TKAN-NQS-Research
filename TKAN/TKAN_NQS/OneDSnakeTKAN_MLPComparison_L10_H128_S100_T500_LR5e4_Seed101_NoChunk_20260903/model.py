"""One-branch TKAN_NQS with native KAN and parameter-matched MLP arms."""

import hashlib
import random
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from tkan.tkan import TKANCell

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))

from TKAN_NQS.OneDSnakeTKAN.model import SnakeTKANNQS


UNITS = 128
SUB_INPUT_DIM = 2
SUB_OUTPUT_DIM = 2
MLP_HIDDEN_UNITS = 8
KAN_ARM = "native_kan"
MLP_ARM = "matched_mlp"
ARMS = (KAN_ARM, MLP_ARM)


@keras.utils.register_keras_serializable(package="tkan_nqs_mlp")
class MatchedMLPBranch(keras.layers.Layer):
    """Traditional 2->8->2 MLP with the KAN branch's 34 trainables."""

    def __init__(self, seed=101, **kwargs):
        super().__init__(**kwargs)
        self.seed = seed

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        self.hidden = keras.layers.Dense(
            MLP_HIDDEN_UNITS,
            activation="tanh",
            use_bias=False,
            kernel_initializer=keras.initializers.LecunNormal(seed=self.seed),
            name="hidden",
        )
        self.output_layer = keras.layers.Dense(
            SUB_OUTPUT_DIM,
            activation=None,
            use_bias=True,
            kernel_initializer=keras.initializers.LecunNormal(seed=self.seed + 1_000),
            bias_initializer="zeros",
            name="output",
        )
        self.hidden.build((None, input_dim))
        self.output_layer.build((None, MLP_HIDDEN_UNITS))
        super().build(input_shape)

    def call(self, inputs, training=False):
        return self.output_layer(self.hidden(inputs, training=training), training=training)


@keras.utils.register_keras_serializable(package="tkan_nqs_mlp")
class MLPTKANCell(TKANCell):
    """Original TKAN recurrence with only its sub-layer factory replaced."""

    def build(self, input_shape):
        input_dim = input_shape[-1]
        if self.sub_kan_input_dim is None:
            self.sub_kan_input_dim = input_dim
        if self.sub_kan_output_dim is None:
            self.sub_kan_output_dim = input_dim

        self.kernel = self.add_weight(
            shape=(input_dim, self.units * 3),
            name="kernel",
            initializer=self.kernel_initializer,
            regularizer=self.kernel_regularizer,
            constraint=self.kernel_constraint,
        )
        self.recurrent_kernel = self.add_weight(
            shape=(self.units, self.units * 3),
            name="recurrent_kernel",
            initializer=self.recurrent_initializer,
            regularizer=self.recurrent_regularizer,
            constraint=self.recurrent_constraint,
        )
        if self.use_bias:
            if self.unit_forget_bias:
                def bias_initializer(_, *args, **kwargs):
                    return keras.ops.concatenate(
                        [
                            self.bias_initializer((self.units,), *args, **kwargs),
                            keras.initializers.get("ones")(
                                (self.units,), *args, **kwargs
                            ),
                            self.bias_initializer((self.units,), *args, **kwargs),
                        ]
                    )
            else:
                bias_initializer = self.bias_initializer
            self.bias = self.add_weight(
                shape=(self.units * 3,),
                name="bias",
                initializer=bias_initializer,
                regularizer=self.bias_regularizer,
                constraint=self.bias_constraint,
            )
        else:
            self.bias = None

        self.tkan_sub_layers = [
            MatchedMLPBranch(seed=self.seed + 100, name="matched_mlp_branch")
        ]
        self.tkan_sub_layers[0].build((None, self.sub_kan_input_dim))
        self.sub_tkan_kernel = self.add_weight(
            shape=(1, self.sub_kan_output_dim * 2),
            name="sub_tkan_kernel",
            initializer=self.recurrent_initializer,
            regularizer=self.recurrent_regularizer,
            constraint=self.recurrent_constraint,
        )
        self.sub_tkan_recurrent_kernel_inputs = self.add_weight(
            shape=(1, input_dim, self.sub_kan_input_dim),
            name="sub_tkan_recurrent_kernel_inputs",
            initializer=self.recurrent_initializer,
            regularizer=self.recurrent_regularizer,
            constraint=self.recurrent_constraint,
        )
        self.sub_tkan_recurrent_kernel_states = self.add_weight(
            shape=(1, self.sub_kan_output_dim, self.sub_kan_input_dim),
            name="sub_tkan_recurrent_kernel_states",
            initializer=self.recurrent_initializer,
            regularizer=self.recurrent_regularizer,
            constraint=self.recurrent_constraint,
        )
        self.aggregated_weight = self.add_weight(
            shape=(self.sub_kan_output_dim, self.units),
            name="aggregated_weight",
            initializer="glorot_uniform",
        )
        self.aggregated_bias = self.add_weight(
            shape=(self.units,),
            name="aggregated_bias",
            initializer="zeros",
        )
        self.built = True


class UnclippedKANSnakeTKANNQS(SnakeTKANNQS):
    """Native one-branch TKAN with the common no-floor probability contract."""

    def _site_probabilities(self, hidden):
        return tf.nn.softmax(self.readout(hidden), axis=1)


class MLPSnakeTKANNQS(UnclippedKANSnakeTKANNQS):
    """One-branch TKAN_NQS whose KAN sub-layer is replaced by the matched MLP."""

    def __init__(
        self,
        lattice_size,
        units=UNITS,
        sub_kan_input_dim=SUB_INPUT_DIM,
        sub_kan_output_dim=SUB_OUTPUT_DIM,
        seed=101,
    ):
        tf.Module.__init__(self, name="snake_mlp_tkan_nqs")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)
        self.units = units
        self.sub_kan_input_dim = sub_kan_input_dim
        self.sub_kan_output_dim = sub_kan_output_dim
        self.cell = MLPTKANCell(
            units,
            sub_kan_configs=[None],
            sub_kan_input_dim=sub_kan_input_dim,
            sub_kan_output_dim=sub_kan_output_dim,
            dropout=0.0,
            recurrent_dropout=0.0,
            seed=seed,
            name="tkan_cell",
        )
        self.readout = keras.layers.Dense(2, name="RNNWF_dense")
        self.phase_readout = keras.layers.Dense(2, name="RNNWF_dense_phase")
        zero_input = tf.zeros((1, 2), tf.float32)
        self.cell(zero_input, self._zero_states(1), training=False)
        self.branch = self.cell.tkan_sub_layers[0]
        self.readout(tf.zeros((1, units), tf.float32))
        self.phase_readout(tf.zeros((1, units), tf.float32))
        self.set_lattice(lattice_size)


def build_model(arm, lattice_size=10, seed=101):
    if arm == KAN_ARM:
        return UnclippedKANSnakeTKANNQS(
            lattice_size,
            units=UNITS,
            sub_kan_input_dim=SUB_INPUT_DIM,
            sub_kan_output_dim=SUB_OUTPUT_DIM,
            seed=seed,
        )
    if arm == MLP_ARM:
        return MLPSnakeTKANNQS(
            lattice_size,
            units=UNITS,
            sub_kan_input_dim=SUB_INPUT_DIM,
            sub_kan_output_dim=SUB_OUTPUT_DIM,
            seed=seed,
        )
    raise ValueError(arm)


def shared_variable_pairs(mlp_model, kan_model):
    return {
        "kernel": (mlp_model.cell.kernel, kan_model.cell.kernel),
        "recurrent_kernel": (
            mlp_model.cell.recurrent_kernel,
            kan_model.cell.recurrent_kernel,
        ),
        "bias": (mlp_model.cell.bias, kan_model.cell.bias),
        "sub_tkan_kernel": (
            mlp_model.cell.sub_tkan_kernel,
            kan_model.cell.sub_tkan_kernel,
        ),
        "sub_tkan_recurrent_kernel_inputs": (
            mlp_model.cell.sub_tkan_recurrent_kernel_inputs,
            kan_model.cell.sub_tkan_recurrent_kernel_inputs,
        ),
        "sub_tkan_recurrent_kernel_states": (
            mlp_model.cell.sub_tkan_recurrent_kernel_states,
            kan_model.cell.sub_tkan_recurrent_kernel_states,
        ),
        "aggregated_weight": (
            mlp_model.cell.aggregated_weight,
            kan_model.cell.aggregated_weight,
        ),
        "aggregated_bias": (
            mlp_model.cell.aggregated_bias,
            kan_model.cell.aggregated_bias,
        ),
        "probability_head_kernel": (
            mlp_model.readout.kernel,
            kan_model.readout.kernel,
        ),
        "probability_head_bias": (
            mlp_model.readout.bias,
            kan_model.readout.bias,
        ),
        "phase_head_kernel": (
            mlp_model.phase_readout.kernel,
            kan_model.phase_readout.kernel,
        ),
        "phase_head_bias": (
            mlp_model.phase_readout.bias,
            kan_model.phase_readout.bias,
        ),
    }


def tensor_sha256(variable):
    array = np.ascontiguousarray(variable.numpy())
    return hashlib.sha256(array.tobytes()).hexdigest()


def pair_shared_initialization(mlp_model, kan_model):
    for mlp_variable, kan_variable in shared_variable_pairs(
        mlp_model,
        kan_model,
    ).values():
        mlp_variable.assign(kan_variable)
    record = {}
    for name, (mlp_variable, kan_variable) in shared_variable_pairs(
        mlp_model,
        kan_model,
    ).items():
        difference = mlp_variable.numpy() - kan_variable.numpy()
        record[name] = {
            "shape": list(mlp_variable.shape),
            "max_abs_error": float(np.max(np.abs(difference))),
            "mlp_sha256": tensor_sha256(mlp_variable),
            "kan_sha256": tensor_sha256(kan_variable),
        }
    return record


def branch_initialization_record(mlp_model, kan_model):
    probe = tf.reshape(tf.linspace(-1.0, 1.0, 64), (32, 2))
    mlp_output = mlp_model.cell.tkan_sub_layers[0](probe, training=False)
    kan_output = kan_model.cell.tkan_sub_layers[0](probe, training=False)
    return {
        "probe_shape": list(probe.shape),
        "mlp_output_shape": list(mlp_output.shape),
        "kan_output_shape": list(kan_output.shape),
        "mlp_output_rms": float(tf.sqrt(tf.reduce_mean(mlp_output**2)).numpy()),
        "kan_output_rms": float(tf.sqrt(tf.reduce_mean(kan_output**2)).numpy()),
        "mlp_trainable_parameters": sum(
            int(np.prod(variable.shape))
            for variable in mlp_model.cell.tkan_sub_layers[0].trainable_variables
        ),
        "kan_trainable_parameters": sum(
            int(np.prod(variable.shape))
            for variable in kan_model.cell.tkan_sub_layers[0].trainable_variables
        ),
        "mlp_nontrainable_parameters": sum(
            int(np.prod(variable.shape))
            for variable in mlp_model.cell.tkan_sub_layers[0].non_trainable_variables
        ),
        "kan_nontrainable_parameters": sum(
            int(np.prod(variable.shape))
            for variable in kan_model.cell.tkan_sub_layers[0].non_trainable_variables
        ),
    }
