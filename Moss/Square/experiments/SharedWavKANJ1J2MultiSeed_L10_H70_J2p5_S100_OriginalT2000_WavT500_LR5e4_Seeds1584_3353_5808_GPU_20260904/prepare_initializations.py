"""Create one canonical original-Moss initialization snapshot per run seed."""

import json
import os
import random
import sys
from pathlib import Path

if os.environ.get("TF_USE_LEGACY_KERAS") != "1":
    raise RuntimeError("Set TF_USE_LEGACY_KERAS=1 before preparing snapshots")

import numpy as np
import tensorflow as tf

from initialization import (
    ALL_ORIGINAL_KEYS,
    INITIALIZATION_DIRECTORY,
    array_sha256,
    file_sha256,
    manifest_path,
    original_tensor_variables,
    snapshot_path,
)
from protocol import HIDDEN_UNITS, LATTICE_SIZE, LOCAL_HILBERT_SIZE, SEEDS


PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT / "arms/original_moss/source"
sys.path.insert(0, str(SOURCE))

from RNN import MDPeriodic, periodic_cMDRNNWavefunction


def build_original(seed):
    tf.keras.backend.clear_session()
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    model = periodic_cMDRNNWavefunction(
        cell=MDPeriodic,
        systemsize_x=LATTICE_SIZE,
        systemsize_y=LATTICE_SIZE,
        units=HIDDEN_UNITS,
        local_hilbert_space=LOCAL_HILBERT_SIZE,
        seed=seed,
        use_complex=True,
        h_symmetries=False,
        kernel_initializer="glorot_uniform",
        tf_dtype=tf.float32,
    )
    build_samples = tf.zeros((2, LATTICE_SIZE**2), dtype=tf.float32)
    model.log_probsamps(build_samples, symmetrize=False, parity=False)
    return model


def main():
    INITIALIZATION_DIRECTORY.mkdir(parents=True, exist_ok=False)
    snapshot_hashes = []
    for seed in SEEDS:
        model = build_original(seed)
        variables = original_tensor_variables(model)
        if set(variables) != set(ALL_ORIGINAL_KEYS):
            raise RuntimeError(
                f"unexpected original variable keys: {tuple(variables)}"
            )
        arrays = {key: variables[key].numpy() for key in ALL_ORIGINAL_KEYS}
        if not all(np.all(np.isfinite(value)) for value in arrays.values()):
            raise RuntimeError(f"non-finite original initialization for seed {seed}")
        parameter_count = sum(int(np.prod(value.shape)) for value in arrays.values())
        if parameter_count != 60_344:
            raise RuntimeError(
                f"expected 60,344 parameters for seed {seed}, found {parameter_count}"
            )
        np.savez(snapshot_path(seed), **arrays)
        snapshot_hash = file_sha256(snapshot_path(seed))
        snapshot_hashes.append(snapshot_hash)
        manifest = {
            "seed": seed,
            "snapshot": str(snapshot_path(seed).resolve()),
            "snapshot_sha256": snapshot_hash,
            "original_rnn": str((SOURCE / "RNN.py").resolve()),
            "original_rnn_sha256": file_sha256(SOURCE / "RNN.py"),
            "generator": str(Path(__file__).resolve()),
            "parameter_count": parameter_count,
            "candidate_update_kernel_exact_equal": bool(
                np.array_equal(arrays["cell_W"], arrays["cell_Wg"])
            ),
            "candidate_update_bias_exact_equal": bool(
                np.array_equal(arrays["cell_b"], arrays["cell_bg"])
            ),
            "tensor_shapes": {
                key: list(value.shape) for key, value in arrays.items()
            },
            "tensor_sha256": {
                key: array_sha256(value) for key, value in arrays.items()
            },
        }
        manifest_path(seed).write_text(json.dumps(manifest, indent=2) + "\n")
        print(
            "INITIALIZATION_READY "
            f"seed={seed} parameters={parameter_count} "
            f"snapshot_sha256={snapshot_hash}",
            flush=True,
        )
    if len(set(snapshot_hashes)) != len(SEEDS):
        raise RuntimeError("different run seeds produced duplicate snapshots")


if __name__ == "__main__":
    main()
