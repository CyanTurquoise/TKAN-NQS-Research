"""Exact compatible-path initialization mapping for the SineGRU factorial."""

import hashlib

import numpy as np


RECURRENT_KEYS = (
    "candidate_hidden_kernel",
    "update_hidden_kernel",
    "candidate_bias",
    "update_bias",
    "merge_kernel",
)

HEAD_KEYS = (
    "amplitude_kernel",
    "amplitude_bias",
    "phase_kernel",
    "phase_bias",
)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def correlation(left, right):
    return float(np.corrcoef(np.ravel(left), np.ravel(right))[0, 1])


def recurrent_arrays(model):
    return {
        "candidate_hidden_kernel": model.cell.candidate_hidden_kernel.numpy(),
        "update_hidden_kernel": model.cell.update_hidden_kernel.numpy(),
        "candidate_bias": model.cell.candidate_bias.numpy(),
        "update_bias": model.cell.update_bias.numpy(),
        "merge_kernel": model.cell.merge_kernel.numpy(),
    }


def head_arrays(model):
    return {
        "amplitude_kernel": model.dense.kernel.numpy(),
        "amplitude_bias": model.dense.bias.numpy(),
        "phase_kernel": model.dense_phase.kernel.numpy(),
        "phase_bias": model.dense_phase.bias.numpy(),
    }


def sine_specific_arrays(model):
    arrays = {
        "branch_spin_kernel": model.cell.branch_spin_kernel.numpy(),
        "branch_state_kernel": model.cell.branch_state_kernel.numpy(),
        "branch_state_coefficients": model.cell.branch_state_coefficients.numpy(),
        "candidate_spin_weight": model.cell.candidate_spin_weight.numpy(),
        "update_spin_weight": model.cell.update_spin_weight.numpy(),
    }
    for index, branch in enumerate(model.cell.branches):
        arrays[f"branch_{index}_phase"] = branch.phase.numpy()
        arrays[f"branch_{index}_frequency"] = branch.frequency.numpy()
        arrays[f"branch_{index}_amplitude_kernel"] = branch.amplitudes.kernel.numpy()
        arrays[f"branch_{index}_amplitude_bias"] = branch.amplitudes.bias.numpy()
    return arrays


def assign_moss_initialization(
    model,
    snapshot_path,
    recurrent_initialization,
    head_initialization,
):
    with np.load(snapshot_path) as data:
        if recurrent_initialization == "moss":
            model.cell.candidate_hidden_kernel.assign(
                data["candidate_hidden_kernel"]
            )
            model.cell.update_hidden_kernel.assign(data["update_hidden_kernel"])
            model.cell.candidate_bias.assign(data["candidate_bias"])
            model.cell.update_bias.assign(data["update_bias"])
            model.cell.merge_kernel.assign(data["merge_kernel"])
        elif recurrent_initialization != "native":
            raise ValueError(
                f"unknown recurrent initialization {recurrent_initialization}"
            )

        if head_initialization == "moss":
            model.dense.kernel.assign(data["amplitude_kernel"])
            model.dense.bias.assign(data["amplitude_bias"])
            model.dense_phase.kernel.assign(data["phase_kernel"])
            model.dense_phase.bias.assign(data["phase_bias"])
        elif head_initialization != "native":
            raise ValueError(f"unknown head initialization {head_initialization}")


def initialization_record(model):
    recurrent = recurrent_arrays(model)
    heads = head_arrays(model)
    sine = sine_specific_arrays(model)
    all_trainable = {
        variable.path: variable.numpy() for variable in model.trainable_variables
    }
    return {
        "candidate_update_hidden_correlation": correlation(
            recurrent["candidate_hidden_kernel"],
            recurrent["update_hidden_kernel"],
        ),
        "recurrent_hashes": {
            name: array_sha256(value) for name, value in recurrent.items()
        },
        "head_hashes": {
            name: array_sha256(value) for name, value in heads.items()
        },
        "sine_specific_hashes": {
            name: array_sha256(value) for name, value in sine.items()
        },
        "trainable_variable_hashes": {
            name: array_sha256(value) for name, value in all_trainable.items()
        },
    }
