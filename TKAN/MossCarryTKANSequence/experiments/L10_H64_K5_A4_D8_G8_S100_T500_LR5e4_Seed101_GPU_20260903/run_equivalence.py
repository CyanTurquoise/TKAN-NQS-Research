"""Record the zero-gain exact-Moss and four-arm pairing preflight."""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
REPOSITORY = PROJECT.parents[3]
sys.path.insert(0, str(REPOSITORY))

from TKAN.MossCarryTKANSequence import (  # noqa: E402
    ARMS,
    EXACT_MOSS,
    PeriodicMossCarryTKANNQS,
    assign_moss_initialization,
    initialization_record,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def build(arm, initialization):
    model = PeriodicMossCarryTKANNQS(
        2, arm=arm, use_complex=True, h_symmetries=False, seed=101
    )
    assign_moss_initialization(model, initialization)
    return model


def main():
    args = parse_args()
    models = {arm: build(arm, args.initialization) for arm in ARMS}
    configurations = tf.constant(list(itertools.product((0.0, 1.0), repeat=4)))
    reference_logp, reference_logpsi = models[EXACT_MOSS].log_probsamps(
        configurations, symmetrize=False, parity=False
    )
    wavefunction_errors = {}
    tensor_hashes = {}
    for arm, model in models.items():
        logp, logpsi = model.log_probsamps(
            configurations, symmetrize=False, parity=False
        )
        wavefunction_errors[arm] = {
            "max_abs_logp_error_vs_anchor": float(
                np.max(np.abs(logp.numpy() - reference_logp.numpy()))
            ),
            "max_abs_logpsi_error_vs_anchor": float(
                np.max(np.abs(logpsi.numpy() - reference_logpsi.numpy()))
            ),
        }
        tensor_hashes[arm] = initialization_record(model)["tensor_sha256"]

    anchor = models[EXACT_MOSS]
    spin_inputs = tuple(
        tf.reshape(tf.linspace(float(index), float(index) + 1.0, 6), (3, 2))
        for index in range(4)
    )
    hidden_states = tuple(
        tf.reshape(tf.linspace(0.01 * index, 1.0 + 0.01 * index, 192), (3, 64))
        for index in range(4)
    )
    previous_cell = tf.reshape(tf.linspace(-0.5, 0.5, 192), (3, 64))
    branch_states = [
        tf.reshape(tf.linspace(index * 0.1, 1.0 + index * 0.1, 24), (3, 8))
        for index in range(5)
    ]
    hidden, _, _ = anchor.cell(
        spin_inputs,
        hidden_states,
        previous_cell,
        branch_states,
        training=False,
    )
    spin_context = tf.concat(spin_inputs, axis=1)
    hidden_context = tf.concat(hidden_states, axis=1)
    full_context = tf.concat((spin_context, hidden_context), axis=1)
    candidate = tf.tanh(
        full_context @ anchor.cell.moss_candidate_kernel
        + anchor.cell.moss_candidate_bias
    )
    update = tf.sigmoid(
        full_context @ anchor.cell.moss_update_kernel
        + anchor.cell.moss_update_bias
    )
    carried = hidden_context @ anchor.cell.merge_kernel
    manual_hidden = update * candidate + (1.0 - update) * carried
    payload = {
        "arms": list(ARMS),
        "parameter_counts": {
            arm: model.parameter_count for arm, model in models.items()
        },
        "nontrainable_parameter_counts": {
            arm: model.nontrainable_parameter_count
            for arm, model in models.items()
        },
        "all_tensor_hashes_paired": all(
            hashes == tensor_hashes[EXACT_MOSS]
            for hashes in tensor_hashes.values()
        ),
        "wavefunction_errors": wavefunction_errors,
        "anchor_manual_cell_max_abs_error": float(
            np.max(np.abs(hidden.numpy() - manual_hidden.numpy()))
        ),
        "l2_probability_normalization_error": float(
            abs(np.sum(np.exp(reference_logp.numpy())) - 1.0)
        ),
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
