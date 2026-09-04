"""Exact mapping from a fresh Moss H64 initialization snapshot."""

import hashlib
from pathlib import Path

import numpy as np


MAPPED_KEYS = (
    "moss_full_candidate_kernel",
    "candidate_bias",
    "moss_full_update_kernel",
    "update_bias",
    "merge_kernel",
    "amplitude_kernel",
    "amplitude_bias",
    "phase_kernel",
    "phase_bias",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def assign_moss_initialization(model, snapshot_path):
    with np.load(snapshot_path) as data:
        model.cell.moss_candidate_kernel.assign(
            data["moss_full_candidate_kernel"]
        )
        model.cell.moss_candidate_bias.assign(data["candidate_bias"])
        model.cell.moss_update_kernel.assign(data["moss_full_update_kernel"])
        model.cell.moss_update_bias.assign(data["update_bias"])
        model.cell.merge_kernel.assign(data["merge_kernel"])
        model.dense.kernel.assign(data["amplitude_kernel"])
        model.dense.bias.assign(data["amplitude_bias"])
        model.dense_phase.kernel.assign(data["phase_kernel"])
        model.dense_phase.bias.assign(data["phase_bias"])


def initialization_record(model):
    arrays = {
        "moss_full_candidate_kernel": model.cell.moss_candidate_kernel.numpy(),
        "candidate_bias": model.cell.moss_candidate_bias.numpy(),
        "moss_full_update_kernel": model.cell.moss_update_kernel.numpy(),
        "update_bias": model.cell.moss_update_bias.numpy(),
        "merge_kernel": model.cell.merge_kernel.numpy(),
        "amplitude_kernel": model.dense.kernel.numpy(),
        "amplitude_bias": model.dense.bias.numpy(),
        "phase_kernel": model.dense_phase.kernel.numpy(),
        "phase_bias": model.dense_phase.bias.numpy(),
        "tkan_input_kernel": model.cell.tkan_input_kernel.numpy(),
        "tkan_hidden_kernel": model.cell.tkan_hidden_kernel.numpy(),
        "tkan_bias": model.cell.tkan_bias.numpy(),
        "branch_spin_kernel": model.cell.branch_spin_kernel.numpy(),
        "branch_state_kernel": model.cell.branch_state_kernel.numpy(),
        "branch_state_coefficients": model.cell.branch_state_coefficients.numpy(),
        "output_kan_weight": model.cell.output_kan_weight.numpy(),
        "output_kan_bias": model.cell.output_kan_bias.numpy(),
    }
    for index, branch in enumerate(model.cell.branches):
        arrays[f"branch_{index}_phase"] = branch.phase.numpy()
        arrays[f"branch_{index}_frequency"] = branch.frequency.numpy()
        arrays[f"branch_{index}_amplitude_kernel"] = branch.amplitudes.kernel.numpy()
        arrays[f"branch_{index}_amplitude_bias"] = branch.amplitudes.bias.numpy()
    return {
        "arm": model.arm,
        "memory_mask": float(model.cell.memory_mask.numpy()),
        "output_kan_mask": float(model.cell.output_kan_mask.numpy()),
        "initial_memory_gain": float(model.cell.memory_gain.numpy()),
        "initial_output_kan_gain": float(model.cell.output_kan_gain.numpy()),
        "parameter_count": model.parameter_count,
        "nontrainable_parameter_count": model.nontrainable_parameter_count,
        "tensor_sha256": {
            name: array_sha256(value) for name, value in arrays.items()
        },
    }
