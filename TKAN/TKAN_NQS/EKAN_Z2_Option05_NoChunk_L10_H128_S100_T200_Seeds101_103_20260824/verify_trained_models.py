"""Restore every trained checkpoint and verify its declared model contract."""

import json
from pathlib import Path

import tensorflow as tf

from protocol import ARM_IDS, LEARNING_RATE, RESULT_SET_ID, SEEDS
from run_experiment import RESULTS_ROOT, build_model
from z2_ekan import swap_z2_pairs


PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / "analysis-output" / "trained-model-verification.json"
Z2_FLOAT32_TOLERANCE = 3e-5


def max_complex_difference(first, second):
    return float(tf.reduce_max(tf.abs(first - second)).numpy())


def main():
    rows = []
    for arm_id in ARM_IDS:
        for seed in SEEDS:
            model = build_model(arm_id, seed)
            optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
            optimizer.build(model.trainable_variables)
            checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer)
            prefix = RESULTS_ROOT / arm_id / f"seed_{seed}" / "checkpoint" / "model"
            checkpoint.read(str(prefix)).assert_consumed()

            configurations = tf.cast(
                tf.random.stateless_uniform(
                    (8, model.num_spins),
                    seed=(seed, 401),
                    maxval=2,
                    dtype=tf.int32,
                ),
                tf.float32,
            )
            log_probability, log_psi = model.log_probsamps(configurations)
            assert bool(tf.reduce_all(tf.math.is_finite(log_probability)))
            assert bool(tf.reduce_all(tf.math.is_finite(tf.math.real(log_psi))))
            assert bool(tf.reduce_all(tf.math.is_finite(tf.math.imag(log_psi))))

            row = {
                "experiment": RESULT_SET_ID,
                "arm_id": arm_id,
                "seed": seed,
                "checkpoint": str(prefix.relative_to(PROJECT)),
                "checkpoint_restored": True,
                "scores_finite": True,
            }
            if arm_id != "baseline_option05":
                branch_inputs = tf.random.stateless_normal(
                    (17, 4), seed=(seed, 503)
                )
                branch_errors = []
                for branch in model.cell.branches:
                    branch_errors.append(
                        max_complex_difference(
                            branch(swap_z2_pairs(branch_inputs)),
                            swap_z2_pairs(branch(branch_inputs)),
                        )
                    )
                row["maximum_branch_z2_error"] = max(branch_errors)
                assert row["maximum_branch_z2_error"] < Z2_FLOAT32_TOLERANCE

            flipped_probability, flipped_log_psi = model.log_probsamps(
                1.0 - configurations
            )
            row["maximum_global_log_probability_flip_error"] = float(
                tf.reduce_max(
                    tf.abs(flipped_probability - log_probability)
                ).numpy()
            )
            row["maximum_global_log_psi_flip_error"] = max_complex_difference(
                flipped_log_psi, log_psi
            )
            if arm_id == "full_z2_ekan":
                assert (
                    row["maximum_global_log_probability_flip_error"]
                    < Z2_FLOAT32_TOLERANCE
                )
                assert (
                    row["maximum_global_log_psi_flip_error"]
                    < Z2_FLOAT32_TOLERANCE
                )
            rows.append(row)

    summary = {
        "experiment": RESULT_SET_ID,
        "checkpoints_verified": len(rows),
        "z2_float32_tolerance": Z2_FLOAT32_TOLERANCE,
        "rows": rows,
    }
    OUTPUT.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
