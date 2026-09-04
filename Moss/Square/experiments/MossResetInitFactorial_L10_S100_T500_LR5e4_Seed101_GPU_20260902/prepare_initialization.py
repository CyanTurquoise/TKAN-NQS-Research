"""Extract a canonical Moss initialization and paired independent/reset tensors."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

if os.environ.get("TF_USE_LEGACY_KERAS") != "1":
    raise RuntimeError("Set TF_USE_LEGACY_KERAS=1 before extracting initialization")

import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
SQUARE = PROJECT.parents[1]
sys.path.insert(0, str(SQUARE))

from RNN import MDPeriodic, periodic_cMDRNNWavefunction


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def correlation(left, right):
    return float(np.corrcoef(left.reshape(-1), right.reshape(-1))[0, 1])


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = args.output_dir / f"moss_factorial_seed{args.seed}.npz"
    manifest_path = args.output_dir / f"moss_factorial_seed{args.seed}.json"
    if snapshot_path.exists() or manifest_path.exists():
        raise FileExistsError(f"initialization artifact already exists for seed {args.seed}")

    tf.keras.backend.clear_session()
    model = periodic_cMDRNNWavefunction(
        systemsize_x=2,
        systemsize_y=2,
        units=70,
        local_hilbert_space=2,
        cell=MDPeriodic,
        use_complex=True,
        h_symmetries=False,
        seed=args.seed,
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
    context_shape = tuple(model.rnn.W.shape)
    bias_shape = tuple(model.rnn.b.shape)
    independent_update_kernel = tf.keras.initializers.VarianceScaling(
        scale=1.0,
        mode="fan_avg",
        distribution="uniform",
        seed=args.seed + 1001,
    )(context_shape, dtype=tf.float32).numpy()
    independent_update_bias = tf.keras.initializers.VarianceScaling(
        scale=1.0,
        mode="fan_avg",
        distribution="uniform",
        seed=args.seed + 1002,
    )(bias_shape, dtype=tf.float32).numpy()
    reset_kernel = tf.keras.initializers.VarianceScaling(
        scale=1.0,
        mode="fan_avg",
        distribution="uniform",
        seed=args.seed + 2001,
    )(context_shape, dtype=tf.float32).numpy()
    reset_bias = tf.keras.initializers.VarianceScaling(
        scale=1.0,
        mode="fan_avg",
        distribution="uniform",
        seed=args.seed + 2002,
    )(bias_shape, dtype=tf.float32).numpy()
    arrays = {
        "cell_W": model.rnn.W.numpy(),
        "cell_b": model.rnn.b.numpy(),
        "cell_Wg": model.rnn.Wg.numpy(),
        "cell_bg": model.rnn.bg.numpy(),
        "cell_Wmerge": model.rnn.Wmerge.numpy(),
        "amplitude_kernel": model.dense.kernel.numpy(),
        "amplitude_bias": model.dense.bias.numpy(),
        "phase_kernel": model.dense_phase.kernel.numpy(),
        "phase_bias": model.dense_phase.bias.numpy(),
        "independent_update_kernel": independent_update_kernel,
        "independent_update_bias": independent_update_bias,
        "reset_kernel": reset_kernel,
        "reset_bias": reset_bias,
    }
    np.savez(snapshot_path, **arrays)
    manifest = {
        "seed": args.seed,
        "tensorflow_version": tf.__version__,
        "python_version": sys.version.split()[0],
        "tf_use_legacy_keras": os.environ["TF_USE_LEGACY_KERAS"],
        "original_rnn_source": str(SQUARE / "RNN.py"),
        "original_rnn_sha256": sha256(SQUARE / "RNN.py"),
        "snapshot": str(snapshot_path),
        "snapshot_sha256": sha256(snapshot_path),
        "candidate_update_kernel_exact_equal": bool(
            np.array_equal(arrays["cell_W"], arrays["cell_Wg"])
        ),
        "candidate_update_bias_exact_equal": bool(
            np.array_equal(arrays["cell_b"], arrays["cell_bg"])
        ),
        "candidate_update_kernel_correlation": correlation(
            arrays["cell_W"], arrays["cell_Wg"]
        ),
        "candidate_independent_update_correlation": correlation(
            arrays["cell_W"], arrays["independent_update_kernel"]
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
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"INITIALIZATION_DONE seed={args.seed} snapshot={snapshot_path} "
        f"W_equal={manifest['candidate_update_kernel_exact_equal']} "
        f"b_equal={manifest['candidate_update_bias_exact_equal']}"
    )


if __name__ == "__main__":
    main()
