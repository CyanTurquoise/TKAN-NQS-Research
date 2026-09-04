"""Extract an untrained H64 Moss initialization for compatible SineGRU paths."""

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
SQUARE = PROJECT.parents[3] / "Moss" / "Square"
SEED = 101
HIDDEN_UNITS = 64
SPIN_CONTEXT_DIM = 8


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if os.environ["TF_USE_LEGACY_KERAS"] != "1":
        raise RuntimeError("TF_USE_LEGACY_KERAS must equal 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = args.output_dir / "moss_h64_seed101_compatible_paths.npz"
    manifest_path = args.output_dir / "moss_h64_seed101_compatible_paths.json"
    if snapshot_path.exists() or manifest_path.exists():
        raise FileExistsError("initialization outputs already exist")

    sys.path.insert(0, str(SQUARE))
    from RNN import MDPeriodic, periodic_cMDRNNWavefunction

    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    model = periodic_cMDRNNWavefunction(
        systemsize_x=2,
        systemsize_y=2,
        units=HIDDEN_UNITS,
        local_hilbert_space=2,
        cell=MDPeriodic,
        use_complex=True,
        h_symmetries=False,
        seed=SEED,
        kernel_initializer="glorot_uniform",
        tf_dtype=tf.float32,
    )
    reference_configurations = tf.constant(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0]],
        tf.float32,
    )
    reference_logp, reference_logpsi = model.log_probsamps(
        reference_configurations,
        symmetrize=False,
        parity=False,
    )

    full_candidate = model.rnn.W.numpy()
    full_update = model.rnn.Wg.numpy()
    arrays = {
        "candidate_hidden_kernel": full_candidate[SPIN_CONTEXT_DIM:, :],
        "update_hidden_kernel": full_update[SPIN_CONTEXT_DIM:, :],
        "candidate_bias": model.rnn.b.numpy(),
        "update_bias": model.rnn.bg.numpy(),
        "merge_kernel": model.rnn.Wmerge.numpy(),
        "amplitude_kernel": model.dense.kernel.numpy(),
        "amplitude_bias": model.dense.bias.numpy(),
        "phase_kernel": model.dense_phase.kernel.numpy(),
        "phase_bias": model.dense_phase.bias.numpy(),
        "moss_full_candidate_kernel": full_candidate,
        "moss_full_update_kernel": full_update,
    }
    expected_shapes = {
        "candidate_hidden_kernel": (256, 64),
        "update_hidden_kernel": (256, 64),
        "candidate_bias": (64,),
        "update_bias": (64,),
        "merge_kernel": (256, 64),
        "amplitude_kernel": (64, 2),
        "amplitude_bias": (2,),
        "phase_kernel": (64, 2),
        "phase_bias": (2,),
        "moss_full_candidate_kernel": (264, 64),
        "moss_full_update_kernel": (264, 64),
    }
    actual_shapes = {name: value.shape for name, value in arrays.items()}
    if actual_shapes != expected_shapes:
        raise RuntimeError(f"unexpected mapped shapes: {actual_shapes}")
    if not np.array_equal(full_candidate, full_update):
        raise RuntimeError("Moss candidate and update kernels are not exactly equal")
    if not np.array_equal(arrays["candidate_bias"], arrays["update_bias"]):
        raise RuntimeError("Moss candidate and update biases are not exactly equal")

    np.savez(snapshot_path, **arrays)
    manifest = {
        "seed": SEED,
        "hidden_units": HIDDEN_UNITS,
        "tensorflow_version": tf.__version__,
        "python_version": sys.version.split()[0],
        "tf_use_legacy_keras": os.environ["TF_USE_LEGACY_KERAS"],
        "source_model": str(SQUARE / "RNN.py"),
        "source_model_sha256": sha256(SQUARE / "RNN.py"),
        "snapshot": str(snapshot_path),
        "snapshot_sha256": sha256(snapshot_path),
        "checkpoint_loaded": False,
        "optimizer_updates_before_snapshot": 0,
        "snapshot_semantics": "fresh untrained original Moss initialization",
        "mapping": {
            "candidate_hidden_kernel": "MDPeriodic.W[8:, :]",
            "update_hidden_kernel": "MDPeriodic.Wg[8:, :]",
            "candidate_bias": "MDPeriodic.b",
            "update_bias": "MDPeriodic.bg",
            "merge_kernel": "MDPeriodic.Wmerge",
            "amplitude_kernel": "periodic_cMDRNNWavefunction.dense.kernel",
            "amplitude_bias": "periodic_cMDRNNWavefunction.dense.bias",
            "phase_kernel": "periodic_cMDRNNWavefunction.dense_phase.kernel",
            "phase_bias": "periodic_cMDRNNWavefunction.dense_phase.bias",
        },
        "candidate_update_kernel_exact_equal": True,
        "candidate_update_bias_exact_equal": True,
        "candidate_update_hidden_correlation": correlation(
            arrays["candidate_hidden_kernel"],
            arrays["update_hidden_kernel"],
        ),
        "tensor_metadata": {
            name: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": array_sha256(value),
            }
            for name, value in arrays.items()
        },
        "reference_configurations": reference_configurations.numpy().tolist(),
        "reference_log_probability": reference_logp.numpy().tolist(),
        "reference_log_psi_real": tf.math.real(reference_logpsi).numpy().tolist(),
        "reference_log_psi_imag": tf.math.imag(reference_logpsi).numpy().tolist(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        "MOSS_INITIALIZATION_DONE "
        f"snapshot={snapshot_path} sha256={manifest['snapshot_sha256']}"
    )


if __name__ == "__main__":
    main()
