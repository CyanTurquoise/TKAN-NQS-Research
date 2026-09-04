"""Seed-paired Moss and shared-WavKAN initialization assignment."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from protocol import (
    ORIGINAL_MOSS,
    SEEDS,
    WAVKAN_CANDIDATE,
    WAVKAN_CARRY,
    WAVKAN_UPDATE,
    wavelet_initializer_seed,
)


PROJECT = Path(__file__).resolve().parent
INITIALIZATION_DIRECTORY = PROJECT / "initializations"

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


def snapshot_path(seed):
    return INITIALIZATION_DIRECTORY / f"moss_seed{int(seed)}.npz"


def manifest_path(seed):
    return INITIALIZATION_DIRECTORY / f"moss_seed{int(seed)}.json"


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


def deterministic_wavelet_weights(variable, seed):
    shape = tuple(int(value) for value in variable.shape)
    input_dim = shape[-1]
    bound = 1.0 / math.sqrt(input_dim)
    generator = np.random.default_rng(wavelet_initializer_seed(seed))
    return generator.uniform(-bound, bound, size=shape).astype(
        variable.dtype.as_numpy_dtype
    )


def initialization_record(model, arm, seed, selected_snapshot=None):
    selected_snapshot = Path(selected_snapshot or snapshot_path(seed)).resolve()
    selected_manifest = manifest_path(seed).resolve()
    original = original_tensor_variables(model)
    wavelet = wavkan_tensor_variables(model)
    return {
        "arm": arm,
        "seed": int(seed),
        "snapshot": str(selected_snapshot),
        "snapshot_sha256": file_sha256(selected_snapshot),
        "manifest": str(selected_manifest),
        "manifest_sha256": file_sha256(selected_manifest),
        "retained_keys": list(RETAINED_KEYS_BY_ARM[arm]),
        "retained_tensor_sha256": {
            key: array_sha256(original[key].numpy())
            for key in RETAINED_KEYS_BY_ARM[arm]
        },
        "wavkan_initializer_seed": (
            wavelet_initializer_seed(seed) if wavelet else None
        ),
        "wavkan_tensor_sha256": {
            key: array_sha256(variable.numpy()) for key, variable in wavelet.items()
        },
        "wavkan_tensor_shapes": {
            key: list(variable.shape) for key, variable in wavelet.items()
        },
    }


def assign_paired_initialization(model, arm, seed, selected_snapshot=None):
    if seed not in SEEDS:
        raise ValueError(f"seed {seed} is outside the locked set {SEEDS}")
    selected_snapshot = Path(selected_snapshot or snapshot_path(seed)).resolve()
    selected_manifest = manifest_path(seed).resolve()
    manifest = json.loads(selected_manifest.read_text())
    if manifest["seed"] != seed:
        raise RuntimeError("initialization manifest seed mismatch")
    if file_sha256(selected_snapshot) != manifest["snapshot_sha256"]:
        raise RuntimeError("canonical Moss initialization snapshot hash mismatch")

    variables = original_tensor_variables(model)
    with np.load(selected_snapshot) as snapshot:
        for key in RETAINED_KEYS_BY_ARM[arm]:
            variables[key].assign(snapshot[key])

    wavelet = wavkan_tensor_variables(model)
    if wavelet:
        wavelet["scale"].assign(np.ones(tuple(wavelet["scale"].shape), np.float32))
        wavelet["translation"].assign(
            np.zeros(tuple(wavelet["translation"].shape), np.float32)
        )
        wavelet["wavelet_weights"].assign(
            deterministic_wavelet_weights(wavelet["wavelet_weights"], seed)
        )
    return initialization_record(model, arm, seed, selected_snapshot)
