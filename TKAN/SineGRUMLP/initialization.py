"""Pair every tensor shared by SineGRU and SineGRUMLP."""

import hashlib

import numpy as np
import tensorflow as tf


def tensor_sha256(variable):
    array = np.ascontiguousarray(variable.numpy())
    return hashlib.sha256(array.tobytes()).hexdigest()


def shared_variable_pairs(mlp_model, sine_model):
    return {
        "candidate_hidden_kernel": (
            mlp_model.cell.candidate_hidden_kernel,
            sine_model.cell.candidate_hidden_kernel,
        ),
        "update_hidden_kernel": (
            mlp_model.cell.update_hidden_kernel,
            sine_model.cell.update_hidden_kernel,
        ),
        "candidate_bias": (
            mlp_model.cell.candidate_bias,
            sine_model.cell.candidate_bias,
        ),
        "update_bias": (
            mlp_model.cell.update_bias,
            sine_model.cell.update_bias,
        ),
        "merge_kernel": (
            mlp_model.cell.merge_kernel,
            sine_model.cell.merge_kernel,
        ),
        "branch_spin_kernel": (
            mlp_model.cell.branch_spin_kernel,
            sine_model.cell.branch_spin_kernel,
        ),
        "branch_state_kernel": (
            mlp_model.cell.branch_state_kernel,
            sine_model.cell.branch_state_kernel,
        ),
        "branch_state_coefficients": (
            mlp_model.cell.branch_state_coefficients,
            sine_model.cell.branch_state_coefficients,
        ),
        "candidate_spin_weight": (
            mlp_model.cell.candidate_spin_weight,
            sine_model.cell.candidate_spin_weight,
        ),
        "update_spin_weight": (
            mlp_model.cell.update_spin_weight,
            sine_model.cell.update_spin_weight,
        ),
        "amplitude_head_kernel": (
            mlp_model.dense.kernel,
            sine_model.dense.kernel,
        ),
        "amplitude_head_bias": (
            mlp_model.dense.bias,
            sine_model.dense.bias,
        ),
        "phase_head_kernel": (
            mlp_model.dense_phase.kernel,
            sine_model.dense_phase.kernel,
        ),
        "phase_head_bias": (
            mlp_model.dense_phase.bias,
            sine_model.dense_phase.bias,
        ),
    }


def pair_shared_initialization(mlp_model, sine_model):
    pairs = shared_variable_pairs(mlp_model, sine_model)
    for mlp_variable, sine_variable in pairs.values():
        mlp_variable.assign(sine_variable)
    return shared_pairing_record(mlp_model, sine_model)


def shared_pairing_record(mlp_model, sine_model):
    record = {}
    for name, (mlp_variable, sine_variable) in shared_variable_pairs(
        mlp_model,
        sine_model,
    ).items():
        difference = mlp_variable.numpy() - sine_variable.numpy()
        record[name] = {
            "shape": list(mlp_variable.shape),
            "max_abs_error": float(np.max(np.abs(difference))),
            "mlp_sha256": tensor_sha256(mlp_variable),
            "sinegru_sha256": tensor_sha256(sine_variable),
        }
    return record


def branch_initialization_record(mlp_model, sine_model):
    probe = tf.reshape(tf.linspace(-1.0, 1.0, 64), (16, 4))
    mlp_outputs = tf.stack(
        [branch(probe, training=False) for branch in mlp_model.cell.branches],
        axis=1,
    )
    sine_outputs = tf.stack(
        [branch(probe, training=False) for branch in sine_model.cell.branches],
        axis=1,
    )
    return {
        "probe_shape": list(probe.shape),
        "mlp_output_shape": list(mlp_outputs.shape),
        "sinekan_output_shape": list(sine_outputs.shape),
        "mlp_output_rms": float(tf.sqrt(tf.reduce_mean(mlp_outputs**2)).numpy()),
        "sinekan_output_rms": float(
            tf.sqrt(tf.reduce_mean(sine_outputs**2)).numpy()
        ),
        "mlp_trainable_parameters_per_branch": [
            sum(int(np.prod(variable.shape)) for variable in branch.trainable_variables)
            for branch in mlp_model.cell.branches
        ],
        "sinekan_trainable_parameters_per_branch": [
            sum(int(np.prod(variable.shape)) for variable in branch.trainable_variables)
            for branch in sine_model.cell.branches
        ],
    }
