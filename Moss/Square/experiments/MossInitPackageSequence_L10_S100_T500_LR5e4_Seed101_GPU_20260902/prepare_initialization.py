"""Create the cumulative initialization-package sequence snapshot."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

if os.environ.get("TF_USE_LEGACY_KERAS") != "1":
    raise RuntimeError("Set TF_USE_LEGACY_KERAS=1 before preparing initialization")
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the historical training GPU")

import numpy as np
import tensorflow as tf


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--base-snapshot", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--former-project", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main():
    args = parse_args()
    base_manifest = json.loads(args.base_manifest.read_text())
    if base_manifest["seed"] != args.seed:
        raise RuntimeError("base initialization seed mismatch")
    if base_manifest["snapshot_sha256"] != sha256(args.base_snapshot):
        raise RuntimeError("base initialization hash mismatch")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"moss_package_sequence_seed{args.seed}.npz"
    manifest_path = args.output_dir / f"moss_package_sequence_seed{args.seed}.json"
    if output.exists() or manifest_path.exists():
        raise FileExistsError("sequence initialization already exists")
    base = np.load(args.base_snapshot)
    arrays = {name: base[name] for name in base.files}
    physical = tf.config.list_physical_devices("GPU")
    if len(physical) != 1:
        raise RuntimeError(f"expected one visible GPU, found {physical}")
    tf.config.experimental.set_memory_growth(physical[0], True)
    strategy = tf.distribute.OneDeviceStrategy("/GPU:0")
    former_source = args.former_project.resolve() / "source"
    sys.path.insert(0, str(former_source))
    spec = importlib.util.spec_from_file_location(
        "former_direct_directional_rnn",
        former_source / "RNN.py",
    )
    former_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = former_module
    spec.loader.exec_module(former_module)
    with strategy.scope():
        former_model = former_module.periodic_cMDRNNWavefunction(
            2,
            2,
            70,
            cell=former_module.MDDirectDirectionalGRU,
            use_complex=True,
            h_symmetries=False,
            seed=args.seed,
            tf_dtype=tf.float32,
        )
        former_model.log_probsamps(tf.zeros((2, 4), tf.float32), False, False)
    arrays.update(
        {
            "independent_candidate_kernel": former_model.rnn.Wcandidate.numpy(),
            "independent_candidate_bias": former_model.rnn.bcandidate.numpy(),
            "independent_merge_kernel": former_model.rnn.Wmerge.numpy(),
            "independent_amplitude_kernel": former_model.dense.kernel.numpy(),
            "independent_amplitude_bias": former_model.dense.bias.numpy(),
            "independent_phase_kernel": former_model.dense_phase.kernel.numpy(),
            "independent_phase_bias": former_model.dense_phase.bias.numpy(),
        }
    )
    np.savez(output, **arrays)
    manifest = {
        "seed": args.seed,
        "tensorflow_version": tf.__version__,
        "python_version": sys.version.split()[0],
        "tf_use_legacy_keras": os.environ["TF_USE_LEGACY_KERAS"],
        "base_snapshot": str(args.base_snapshot.resolve()),
        "base_snapshot_sha256": sha256(args.base_snapshot),
        "base_manifest": str(args.base_manifest.resolve()),
        "base_manifest_sha256": sha256(args.base_manifest),
        "former_direct_project": str(args.former_project.resolve()),
        "former_direct_rnn_sha256": sha256(former_source / "RNN.py"),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "former_tensor_device": former_model.rnn.Wcandidate.device,
        "snapshot": str(output),
        "snapshot_sha256": sha256(output),
        "sequence": {
            "S0": "Moss candidate, Wmerge, and heads",
            "S1": "S0 with independent amplitude and phase heads",
            "S2": "S1 with independent Wmerge",
            "S3": "S2 with independent candidate kernel and bias",
        },
        "fixed_across_arms": [
            "independent update kernel and bias",
            "reset kernel and bias",
            "reset alpha = 1",
        ],
        "replacement_tensor_provenance": (
            "reconstructed by instantiating the exact former DirectDirectionalGRU "
            "H70 source, seed, TensorFlow environment, and GPU device"
        ),
        "tensor_metadata": {
            name: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": array_sha256(value),
            }
            for name, value in arrays.items()
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"SEQUENCE_INITIALIZATION_DONE snapshot={output}")


if __name__ == "__main__":
    main()
