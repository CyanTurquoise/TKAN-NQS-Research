"""Bitwise pairing of every retained Moss tensor across the four arms."""

import hashlib
import json
from pathlib import Path

import numpy as np

from protocol import (
    ORIGINAL_MOSS,
    WAVKAN_CANDIDATE,
    WAVKAN_CARRY,
    WAVKAN_UPDATE,
)


PROJECT = Path(__file__).resolve().parent
CANONICAL_PROJECT = (
    PROJECT.parent
    / "MossResetInitFactorial_L10_S100_T500_LR5e4_Seed101_GPU_20260902"
)
CANONICAL_SNAPSHOT = (
    CANONICAL_PROJECT / "initializations/moss_factorial_seed101.npz"
)
CANONICAL_MANIFEST = (
    CANONICAL_PROJECT / "initializations/moss_factorial_seed101.json"
)

ALL_ORIGINAL_KEYS = (
    "cell_W",
    "cell_b",
    "cell_Wg",
    "cell_bg",
    "cell_Wmerge",
    "amplitude_kernel",
    "amplitude_bias",
    "phase_kernel",
    "phase_bias",
)
RETAINED_KEYS_BY_ARM = {
    ORIGINAL_MOSS: ALL_ORIGINAL_KEYS,
    WAVKAN_CANDIDATE: tuple(key for key in ALL_ORIGINAL_KEYS if key != "cell_W"),
    WAVKAN_UPDATE: tuple(key for key in ALL_ORIGINAL_KEYS if key != "cell_Wg"),
    WAVKAN_CARRY: tuple(key for key in ALL_ORIGINAL_KEYS if key != "cell_Wmerge"),
}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha256(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def original_tensor_variables(model):
    variables = {
        "cell_b": model.rnn.b,
        "cell_bg": model.rnn.bg,
        "amplitude_kernel": model.dense.kernel,
        "amplitude_bias": model.dense.bias,
        "phase_kernel": model.dense_phase.kernel,
        "phase_bias": model.dense_phase.bias,
    }
    if hasattr(model.rnn, "W"):
        variables["cell_W"] = model.rnn.W
    if hasattr(model.rnn, "Wg"):
        variables["cell_Wg"] = model.rnn.Wg
    if hasattr(model.rnn, "Wmerge"):
        variables["cell_Wmerge"] = model.rnn.Wmerge
    return variables


def wavkan_tensor_variables(model):
    for attribute in ("W_wavkan", "Wg_wavkan", "Wmerge_wavkan"):
        if hasattr(model.rnn, attribute):
            layer = getattr(model.rnn, attribute)
            return {
                "scale": layer.scale,
                "translation": layer.translation,
                "wavelet_weights": layer.wavelet_weights,
            }
    return {}


def initialization_record(model, arm):
    original = original_tensor_variables(model)
    wavelet = wavkan_tensor_variables(model)
    return {
        "arm": arm,
        "snapshot": str(CANONICAL_SNAPSHOT),
        "snapshot_sha256": file_sha256(CANONICAL_SNAPSHOT),
        "manifest": str(CANONICAL_MANIFEST),
        "manifest_sha256": file_sha256(CANONICAL_MANIFEST),
        "retained_keys": list(RETAINED_KEYS_BY_ARM[arm]),
        "retained_tensor_sha256": {
            key: array_sha256(original[key].numpy())
            for key in RETAINED_KEYS_BY_ARM[arm]
        },
        "wavkan_tensor_sha256": {
            key: array_sha256(variable.numpy()) for key, variable in wavelet.items()
        },
        "wavkan_tensor_shapes": {
            key: list(variable.shape) for key, variable in wavelet.items()
        },
    }


def assign_retained_initialization(
    model,
    arm,
    snapshot_path=CANONICAL_SNAPSHOT,
):
    snapshot_path = Path(snapshot_path)
    manifest = json.loads(CANONICAL_MANIFEST.read_text())
    if file_sha256(snapshot_path) != manifest["snapshot_sha256"]:
        raise RuntimeError("canonical Moss initialization snapshot hash mismatch")
    variables = original_tensor_variables(model)
    with np.load(snapshot_path) as snapshot:
        for key in RETAINED_KEYS_BY_ARM[arm]:
            variables[key].assign(snapshot[key])
    return initialization_record(model, arm)
