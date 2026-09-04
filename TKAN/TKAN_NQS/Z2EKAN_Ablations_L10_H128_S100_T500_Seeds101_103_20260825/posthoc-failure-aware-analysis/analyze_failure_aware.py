"""Failure-aware post-hoc analysis for the locked 500-step ablation."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


POSTHOC_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = POSTHOC_DIR.parent
sys.path.insert(0, str(EXPERIMENT_DIR))

import analyze_results as locked  # noqa: E402
from protocol import (  # noqa: E402
    ARM_CONFIGS,
    ARM_IDS,
    EXPECTED_PARAMETER_COUNTS,
    LEARNING_RATE,
    RESULT_SET_ID,
    SEEDS,
    STEPS,
    experiment_protocol,
)


DEFAULT_RESULTS_ROOT = EXPERIMENT_DIR / "results" / RESULT_SET_ID
DEFAULT_OUTPUT = POSTHOC_DIR / "analysis-output"
PRIMARY_METRIC = locked.PRIMARY_METRIC
TRAINING_FIELDS = locked.TRAINING_FIELDS
NUMERIC_TRAINING_FIELDS = locked.NUMERIC_TRAINING_FIELDS
STEP_SUMMARY_METRICS = locked.STEP_SUMMARY_METRICS
ARM_SUMMARY_METRICS = locked.ARM_SUMMARY_METRICS
THRESHOLDS = locked.THRESHOLDS
CONTRAST_SPECS = locked.CONTRAST_SPECS

REQUIRED_RUN_ENTRIES = {
    "checkpoint",
    "protocol.json",
    "result.json",
    "run.jsonl",
    "training.csv",
}
RESULT_FIELDS = {
    "training_rows",
    "first_step_diagnostics",
    "first_energy_per_site",
    "final_energy_per_site",
    "best_energy_per_site",
    PRIMARY_METRIC,
    "final_minus_first_energy_per_site",
    "first_step_seconds",
    "post_trace_mean_step_seconds",
    "training_seconds",
    "wall_seconds",
    "checkpoint",
    "trainable_variable_devices",
}
DIAGNOSTIC_FIELDS = (
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "mean_abs_centered_local_energy_per_site",
    "raw_gradient_l2",
    "clipped_gradient_l2",
    "gradient_max_abs",
    "parameter_update_l2",
    "sample_mean_spin",
    "sample_mean_abs_magnetization",
    "step_seconds",
)

DECISION_SPECS = (
    {
        "name": "matched_branch_transform",
        "hypothesis": "matched_gated_ekan_branch_penalty",
        "candidate": "original_bspline_1branch",
        "reference": "z2_1branch_dropin",
        "diagnostic": "original_early",
        "diagnostic_summary": (
            "One branch and 2-to-2 dimensions are matched; the diagnostic "
            "requires lower first-10 energy for the original branch."
        ),
        "interpretation": (
            "The gated Z2-EKAN branch transform hinders the matched drop-in "
            "recurrence within this budget."
        ),
    },
    {
        "name": "original_vs_full_onebranch",
        "hypothesis": "original_advantage_over_full_onebranch",
        "candidate": "original_bspline_1branch",
        "reference": "z2_1branch_full",
        "diagnostic": "candidate_early",
        "diagnostic_summary": (
            "The diagnostic requires lower first-10 energy for the original; "
            "whole-model symmetry and effective capacity remain different."
        ),
        "interpretation": (
            "The full one-branch Z2 design underperforms the original within "
            "this budget, with symmetry and capacity still confounded."
        ),
    },
    {
        "name": "branch_shape",
        "hypothesis": "fivebranch_shape_hindrance",
        "candidate": "z2_1branch_full",
        "reference": "z2_5branch_full",
        "diagnostic": "candidate_early",
        "diagnostic_summary": (
            "Both arms use full Z2 and the same gated EKAN basis; the "
            "diagnostic requires lower first-10 energy for one branch."
        ),
        "interpretation": (
            "The five-branch 4-to-8 recurrent shape hinders performance "
            "relative to the one-branch 2-to-2 full-Z2 shape."
        ),
    },
    {
        "name": "normalization",
        "hypothesis": "missing_layernorm_hindrance",
        "candidate": "z2_5branch_layernorm",
        "reference": "z2_5branch_full",
        "diagnostic": "candidate_early",
        "diagnostic_summary": (
            "The structural change is the pair-tied Z2 LayerNorm; the "
            "diagnostic requires lower first-10 energy."
        ),
        "interpretation": (
            "Missing Z2-compatible LayerNorm hinders the five-branch model "
            "within this budget."
        ),
    },
    {
        "name": "input_multiplication",
        "hypothesis": "multiplicative_x_gate_hindrance",
        "candidate": "z2_5branch_pure_basis",
        "reference": "z2_5branch_full",
        "diagnostic": "pure_basis",
        "diagnostic_summary": (
            "The diagnostic requires lower first-10 energy plus larger "
            "raw-gradient and parameter-update norms after removing the x "
            "multiplier."
        ),
        "interpretation": (
            "The multiplicative x gate suppresses useful early optimization "
            "signal and hinders the five-branch model."
        ),
    },
    {
        "name": "initialization_sign",
        "hypothesis": "missing_marshall_phase_hindrance",
        "candidate": "z2_5branch_marshall",
        "reference": "z2_5branch_full",
        "diagnostic": "marshall",
        "diagnostic_summary": (
            "The diagnostic requires lower first-10 energy and larger "
            "centered-local-energy and absolute-loss signals."
        ),
        "interpretation": (
            "Missing exact Marshall phase structure traps the standard "
            "five-branch model near a weak-signal state."
        ),
    },
    {
        "name": "symmetry_consistency",
        "hypothesis": "branch_only_symmetry_inconsistency_hindrance",
        "candidate": "z2_1branch_full",
        "reference": "z2_1branch_dropin",
        "diagnostic": "candidate_early",
        "diagnostic_summary": (
            "The structural change closes Z2 through the recurrence and "
            "heads; the diagnostic requires lower first-10 energy."
        ),
        "interpretation": (
            "Constraining only the branch while leaving the recurrence "
            "unrestricted hinders the one-branch model."
        ),
    },
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value):
    return bool(np.isfinite(float(value)))


def values_equal(left, right):
    if isinstance(left, float) or isinstance(right, float):
        return bool(np.isclose(left, right, equal_nan=True))
    return left == right


def read_json(path):
    return json.loads(path.read_text())


def read_events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_training(path):
    return locked.read_training(path)


def checkpoint_files(run_dir):
    checkpoint = run_dir / "checkpoint" / "model"
    return checkpoint, checkpoint.with_suffix(".index"), list(
        checkpoint.parent.glob("model.data-*-of-*")
    )


def validate_completed_structure(run, experiment_dir):
    arm_id = run["arm_id"]
    seed = run["seed"]
    run_dir = run["run_dir"]
    protocol = run["protocol"]
    result = run["result"]
    training = run["training"]
    events = run["events"]

    assert {entry.name for entry in run_dir.iterdir()} == REQUIRED_RUN_ENTRIES
    assert len(training) == STEPS
    assert [row["step"] for row in training] == list(range(1, STEPS + 1))

    dependencies = protocol["source_dependencies"]
    counts = EXPECTED_PARAMETER_COUNTS[arm_id]
    expected_protocol = experiment_protocol(
        arm_id=arm_id,
        seed=seed,
        model_class=ARM_CONFIGS[arm_id]["model_class"],
        parameter_count=counts["raw"],
        effective_parameter_count=counts["effective"],
        source_dependencies=dependencies,
    )
    expected_protocol["runtime_environment"] = protocol["runtime_environment"]
    assert protocol == expected_protocol
    assert set(result) == set(protocol) | RESULT_FIELDS
    assert all(result[key] == value for key, value in protocol.items())
    assert result["training_rows"] == STEPS
    assert set(result["first_step_diagnostics"]) == set(DIAGNOSTIC_FIELDS)
    assert all(
        values_equal(result["first_step_diagnostics"][key], training[0][key])
        for key in DIAGNOSTIC_FIELDS
    )

    energies = np.asarray(
        [row["energy_per_site"] for row in training], dtype=np.float64
    )
    assert np.isclose(result["first_energy_per_site"], energies[0], equal_nan=True)
    assert np.isclose(result["final_energy_per_site"], energies[-1], equal_nan=True)
    assert np.isclose(
        result["best_energy_per_site"], np.min(energies), equal_nan=True
    )
    assert np.isclose(
        result[PRIMARY_METRIC], np.mean(energies[-10:]), equal_nan=True
    )
    assert np.isclose(
        result["final_minus_first_energy_per_site"],
        energies[-1] - energies[0],
        equal_nan=True,
    )
    assert np.isclose(result["first_step_seconds"], training[0]["step_seconds"])
    assert np.isclose(
        result["post_trace_mean_step_seconds"],
        np.mean([row["step_seconds"] for row in training[1:]]),
        equal_nan=True,
    )
    assert np.isclose(
        result["training_seconds"],
        np.sum([row["step_seconds"] for row in training]),
        equal_nan=True,
    )
    assert result["wall_seconds"] >= result["training_seconds"]
    assert all(np.isclose(row["learning_rate"], LEARNING_RATE) for row in training)
    assert all(row["step_seconds"] > 0.0 for row in training)

    checkpoint, checkpoint_index, data_shards = checkpoint_files(run_dir)
    assert checkpoint_index.is_file()
    assert len(data_shards) == 1
    assert experiment_dir / result["checkpoint"] == checkpoint
    assert result["trainable_variable_devices"]
    assert all(
        "GPU:0" in device for device in result["trainable_variable_devices"]
    )
    assert not (run_dir / "evaluation.csv").exists()

    assert len(events) == STEPS + 2
    assert events[0]["event"] == "run_start"
    assert events[0]["arm_id"] == arm_id
    assert events[0]["seed"] == seed
    assert events[-1]["event"] == "run_done"
    assert events[-1]["arm_id"] == arm_id
    assert events[-1]["seed"] == seed
    for event, row in zip(events[1:-1], training):
        assert event["event"] == "training_step"
        assert event["arm_id"] == arm_id
        assert event["seed"] == seed
        assert all(values_equal(event[field], row[field]) for field in TRAINING_FIELDS)


def incomplete_status(arm_id, seed, run_dir, present, training, events, reason):
    rows = len(training) if training is not None else 0
    finite_prefix = 0
    if training is not None:
        for row in training:
            if not all(finite(row[field]) for field in NUMERIC_TRAINING_FIELDS):
                break
            finite_prefix += 1
    return {
        "arm_id": arm_id,
        "arm_label": locked.ARM_LABELS[arm_id],
        "seed": seed,
        "status": "incomplete",
        "analysis_eligible": False,
        **present,
        "training_rows": rows,
        "event_rows": len(events) if events is not None else 0,
        "run_start_present": bool(events and events[0].get("event") == "run_start"),
        "run_done_present": bool(events and events[-1].get("event") == "run_done"),
        "finite_prefix_rows": finite_prefix,
        "last_finite_step": finite_prefix or None,
        "first_nonfinite_step": None,
        "rows_with_any_nonfinite": 0,
        "first_nonfinite_fields": "",
        "first_nonfinite_step_by_field": "{}",
        "last_finite_energy_per_site": (
            training[finite_prefix - 1]["energy_per_site"] if finite_prefix else None
        ),
        "first_energy_per_site": None,
        "final_energy_per_site": None,
        "best_energy_per_site": None,
        PRIMARY_METRIC: None,
        "source_manifest_sha256": None,
        "failure_reason": reason,
    }


def classify_run(experiment_dir, run_dir, arm_id, seed):
    if not run_dir.is_dir():
        present = {
            "run_directory_present": False,
            "protocol_present": False,
            "training_present": False,
            "events_present": False,
            "result_present": False,
            "checkpoint_index_present": False,
            "checkpoint_data_shards": 0,
        }
        return incomplete_status(
            arm_id, seed, run_dir, present, None, None, "run_directory_missing"
        ), None

    actual_entries = {entry.name for entry in run_dir.iterdir()}
    assert actual_entries <= REQUIRED_RUN_ENTRIES
    protocol_path = run_dir / "protocol.json"
    training_path = run_dir / "training.csv"
    events_path = run_dir / "run.jsonl"
    result_path = run_dir / "result.json"
    _, checkpoint_index, data_shards = checkpoint_files(run_dir)
    present = {
        "run_directory_present": True,
        "protocol_present": protocol_path.is_file(),
        "training_present": training_path.is_file(),
        "events_present": events_path.is_file(),
        "result_present": result_path.is_file(),
        "checkpoint_index_present": checkpoint_index.is_file(),
        "checkpoint_data_shards": len(data_shards),
    }
    training = read_training(training_path) if present["training_present"] else None
    events = read_events(events_path) if present["events_present"] else None
    complete = (
        actual_entries == REQUIRED_RUN_ENTRIES
        and all(
            present[key]
            for key in (
                "protocol_present",
                "training_present",
                "events_present",
                "result_present",
                "checkpoint_index_present",
            )
        )
        and present["checkpoint_data_shards"] == 1
        and len(training) == STEPS
        and len(events) == STEPS + 2
        and events[-1].get("event") == "run_done"
    )
    if not complete:
        missing = sorted(REQUIRED_RUN_ENTRIES - actual_entries)
        reason = (
            f"missing_artifacts:{';'.join(missing)}"
            if missing
            else f"incomplete_rows:training={len(training)};events={len(events)}"
        )
        return incomplete_status(
            arm_id, seed, run_dir, present, training, events, reason
        ), None

    run = {
        "arm_id": arm_id,
        "seed": seed,
        "run_dir": run_dir,
        "protocol": read_json(protocol_path),
        "result": read_json(result_path),
        "training": training,
        "events": events,
    }
    validate_completed_structure(run, experiment_dir)

    bad_rows = [
        row
        for row in training
        if not all(finite(row[field]) for field in NUMERIC_TRAINING_FIELDS)
    ]
    finite_prefix = 0
    for row in training:
        if not all(finite(row[field]) for field in NUMERIC_TRAINING_FIELDS):
            break
        finite_prefix += 1
    first_bad = bad_rows[0] if bad_rows else None
    first_nonfinite_by_field = {
        field: next(
            (
                row["step"]
                for row in training
                if not finite(row[field])
            ),
            None,
        )
        for field in NUMERIC_TRAINING_FIELDS
    }
    status = "completed_nonfinite" if bad_rows else "complete_finite"
    failure_reason = (
        f"first_nonfinite_step={first_bad['step']}"
        if first_bad is not None
        else ""
    )
    result = run["result"]
    status_row = {
        "arm_id": arm_id,
        "arm_label": locked.ARM_LABELS[arm_id],
        "seed": seed,
        "status": status,
        "analysis_eligible": status == "complete_finite",
        **present,
        "training_rows": len(training),
        "event_rows": len(events),
        "run_start_present": events[0]["event"] == "run_start",
        "run_done_present": events[-1]["event"] == "run_done",
        "finite_prefix_rows": finite_prefix,
        "last_finite_step": finite_prefix or None,
        "first_nonfinite_step": first_bad["step"] if first_bad else None,
        "rows_with_any_nonfinite": len(bad_rows),
        "first_nonfinite_fields": (
            ";".join(
                field
                for field in NUMERIC_TRAINING_FIELDS
                if not finite(first_bad[field])
            )
            if first_bad
            else ""
        ),
        "first_nonfinite_step_by_field": json.dumps(
            first_nonfinite_by_field, sort_keys=True
        ),
        "last_finite_energy_per_site": (
            training[finite_prefix - 1]["energy_per_site"]
            if finite_prefix
            else None
        ),
        "first_energy_per_site": (
            result["first_energy_per_site"]
            if finite(result["first_energy_per_site"])
            else None
        ),
        "final_energy_per_site": (
            result["final_energy_per_site"]
            if finite(result["final_energy_per_site"])
            else None
        ),
        "best_energy_per_site": (
            result["best_energy_per_site"]
            if finite(result["best_energy_per_site"])
            else None
        ),
        PRIMARY_METRIC: (
            result[PRIMARY_METRIC] if finite(result[PRIMARY_METRIC]) else None
        ),
        "source_manifest_sha256": run["protocol"]["source_dependencies"][
            "source_manifest_sha256"
        ],
        "failure_reason": failure_reason,
    }
    return status_row, run


def collect_runs(experiment_dir, results_root):
    expected_arms = set(ARM_IDS)
    actual_arms = {entry.name for entry in results_root.iterdir()}
    assert actual_arms <= expected_arms
    status_rows = []
    complete_runs = []
    all_completed_runs = []
    for arm_id in ARM_IDS:
        arm_dir = results_root / arm_id
        if arm_dir.is_dir():
            actual_seeds = {entry.name for entry in arm_dir.iterdir()}
            expected_seeds = {f"seed_{seed}" for seed in SEEDS}
            assert actual_seeds <= expected_seeds
        for seed in SEEDS:
            status, run = classify_run(
                experiment_dir,
                arm_dir / f"seed_{seed}",
                arm_id,
                seed,
            )
            status_rows.append(status)
            if run is not None:
                all_completed_runs.append(run)
            if status["status"] == "complete_finite":
                complete_runs.append(run)
    assert len(status_rows) == len(ARM_IDS) * len(SEEDS)
    source_hashes = {
        run["protocol"]["source_dependencies"]["source_manifest_sha256"]
        for run in all_completed_runs
    }
    assert len(source_hashes) == 1
    return status_rows, complete_runs, all_completed_runs


def eligible_arms(status_rows):
    return [
        arm_id
        for arm_id in ARM_IDS
        if all(
            row["status"] == "complete_finite"
            for row in status_rows
            if row["arm_id"] == arm_id
        )
    ]


def build_complete_seed_rows(complete_runs, eligible):
    eligible_runs = [run for run in complete_runs if run["arm_id"] in eligible]
    rows = locked.build_seed_rows(eligible_runs)
    assert len(rows) == len(eligible) * len(SEEDS)
    return rows


def empty_arm_statistics(row):
    for metric in ARM_SUMMARY_METRICS:
        row[f"{metric}_mean"] = None
        row[f"{metric}_sd"] = None
    row[f"{PRIMARY_METRIC}_bootstrap_95_lower"] = None
    row[f"{PRIMARY_METRIC}_bootstrap_95_upper"] = None
    row[f"{PRIMARY_METRIC}_bootstrap_resamples"] = None
    for key, _ in THRESHOLDS:
        row[f"{key}_crossed_seeds"] = None
        row[f"{key}_mean_step_among_crossed"] = None


def build_arm_rows(seed_rows, status_rows, eligible):
    arm_rows = []
    for arm_id in ARM_IDS:
        arm_status = [row for row in status_rows if row["arm_id"] == arm_id]
        summary = {
            "arm_id": arm_id,
            "arm_label": locked.ARM_LABELS[arm_id],
            "analysis_status": (
                "eligible" if arm_id in eligible else "not_evaluable"
            ),
            "planned_seeds": len(SEEDS),
            "complete_finite_runs": sum(
                row["status"] == "complete_finite" for row in arm_status
            ),
            "completed_nonfinite_runs": sum(
                row["status"] == "completed_nonfinite" for row in arm_status
            ),
            "incomplete_runs": sum(
                row["status"] == "incomplete" for row in arm_status
            ),
            "parameter_count": EXPECTED_PARAMETER_COUNTS[arm_id]["raw"],
            "effective_parameter_count": EXPECTED_PARAMETER_COUNTS[arm_id][
                "effective"
            ],
            "failure_reason": ";".join(
                f"seed_{row['seed']}:{row['status']}:{row['failure_reason']}"
                for row in arm_status
                if row["status"] != "complete_finite"
            ),
        }
        if arm_id not in eligible:
            empty_arm_statistics(summary)
            arm_rows.append(summary)
            continue

        rows = [row for row in seed_rows if row["arm_id"] == arm_id]
        assert len(rows) == len(SEEDS)
        for metric in ARM_SUMMARY_METRICS:
            mean, sd = locked.mean_sd([row[metric] for row in rows])
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_sd"] = sd
        lower, upper, count = locked.exhaustive_bootstrap_mean_interval(
            [row[PRIMARY_METRIC] for row in rows]
        )
        summary[f"{PRIMARY_METRIC}_bootstrap_95_lower"] = lower
        summary[f"{PRIMARY_METRIC}_bootstrap_95_upper"] = upper
        summary[f"{PRIMARY_METRIC}_bootstrap_resamples"] = count
        for key, _ in THRESHOLDS:
            values = [
                row[f"first_step_{key}"]
                for row in rows
                if row[f"first_step_{key}"] is not None
            ]
            summary[f"{key}_crossed_seeds"] = len(values)
            summary[f"{key}_mean_step_among_crossed"] = (
                float(np.mean(values)) if values else None
            )
        arm_rows.append(summary)
    return arm_rows


def build_complete_training_rows(complete_runs, eligible):
    rows = []
    for run in complete_runs:
        if run["arm_id"] not in eligible:
            continue
        for training_row in run["training"]:
            rows.append(
                {
                    "arm_id": run["arm_id"],
                    "arm_label": locked.ARM_LABELS[run["arm_id"]],
                    "seed": run["seed"],
                    **training_row,
                }
            )
    assert len(rows) == len(eligible) * len(SEEDS) * STEPS
    return rows


def build_complete_step_rows(combined_rows, eligible):
    grouped = {
        (arm_id, step): []
        for arm_id in eligible
        for step in range(1, STEPS + 1)
    }
    for row in combined_rows:
        grouped[(row["arm_id"], row["step"])].append(row)
    rows = []
    for arm_id in eligible:
        for step in range(1, STEPS + 1):
            group = grouped[(arm_id, step)]
            assert len(group) == len(SEEDS)
            summary = {
                "arm_id": arm_id,
                "arm_label": locked.ARM_LABELS[arm_id],
                "step": step,
                "n_seeds": len(group),
            }
            for metric in STEP_SUMMARY_METRICS:
                mean, sd = locked.mean_sd([row[metric] for row in group])
                summary[f"{metric}_mean"] = mean
                summary[f"{metric}_sd"] = sd
            rows.append(summary)
    return rows


def paired_values(seed_rows, variant, reference, metric):
    return locked.paired_values(seed_rows, variant, reference, metric)


def blocked_reason(status_rows, variant, reference):
    blocked = [
        row
        for row in status_rows
        if row["arm_id"] in (variant, reference)
        and row["status"] != "complete_finite"
    ]
    return ";".join(
        f"{row['arm_id']}/seed_{row['seed']}={row['status']}"
        for row in blocked
    )


def empty_contrast_row(contrast_id, family, variant, reference, reason):
    row = {
        "contrast": contrast_id,
        "family": family,
        "variant_arm_id": variant,
        "reference_arm_id": reference,
        "analysis_status": "not_evaluable",
        "failure_reason": reason,
        "planned_pairs": len(SEEDS),
        "n_pairs": None,
    }
    for seed in SEEDS:
        row[f"seed_{seed}_difference"] = None
    for field in (
        "paired_mean_difference",
        "paired_mean_improvement",
        "paired_difference_sd",
        "paired_median_difference",
        "paired_cohen_dz",
        "matched_pairs_sign_effect",
        "nonzero_pairs",
        "lower_energy_wins",
        "higher_energy_losses",
        "variant_lower_energy_wins",
        "variant_higher_energy_losses",
        "ties",
        "exhaustive_bootstrap_95_percentile_lower",
        "exhaustive_bootstrap_95_percentile_upper",
        "exhaustive_bootstrap_resamples",
        "exact_two_sided_sign_flip_p",
        "holm_adjusted_p",
    ):
        row[field] = None
    for metric in (
        "first_10_mean_energy_per_site",
        "first_10_mean_energy_std_per_site",
        "first_10_mean_abs_loss",
        "first_10_mean_abs_centered_local_energy_per_site",
        "first_10_mean_raw_gradient_l2",
        "first_10_mean_clipped_gradient_l2",
        "first_10_mean_parameter_update_l2",
        "late_401_500_energy_slope_per_step",
        "training_seconds",
    ):
        row[f"paired_mean_{metric}_difference"] = None
    row["holm_family_size"] = len(CONTRAST_SPECS)
    return row


def build_contrast_rows(seed_rows, status_rows, eligible):
    diagnostic_metrics = (
        "first_10_mean_energy_per_site",
        "first_10_mean_energy_std_per_site",
        "first_10_mean_abs_loss",
        "first_10_mean_abs_centered_local_energy_per_site",
        "first_10_mean_raw_gradient_l2",
        "first_10_mean_clipped_gradient_l2",
        "first_10_mean_parameter_update_l2",
        "late_401_500_energy_slope_per_step",
        "training_seconds",
    )
    rows = []
    raw_for_holm = []
    for contrast_id, variant, reference, family in CONTRAST_SPECS:
        if variant not in eligible or reference not in eligible:
            rows.append(
                empty_contrast_row(
                    contrast_id,
                    family,
                    variant,
                    reference,
                    blocked_reason(status_rows, variant, reference),
                )
            )
            raw_for_holm.append(1.0)
            continue
        differences = paired_values(
            seed_rows, variant, reference, PRIMARY_METRIC
        )
        lower, upper, count = locked.exhaustive_bootstrap_mean_interval(
            differences
        )
        difference_sd = float(np.std(differences, ddof=1))
        wins = int(np.sum(differences < 0.0))
        losses = int(np.sum(differences > 0.0))
        ties = int(np.sum(differences == 0.0))
        nonzero = wins + losses
        raw_p = locked.exact_sign_flip_pvalue(differences)
        row = {
            "contrast": contrast_id,
            "family": family,
            "variant_arm_id": variant,
            "reference_arm_id": reference,
            "analysis_status": "evaluated",
            "failure_reason": "",
            "planned_pairs": len(SEEDS),
            "n_pairs": len(SEEDS),
            **{
                f"seed_{seed}_difference": float(differences[index])
                for index, seed in enumerate(SEEDS)
            },
            "paired_mean_difference": float(np.mean(differences)),
            "paired_mean_improvement": float(-np.mean(differences)),
            "paired_difference_sd": difference_sd,
            "paired_median_difference": float(np.median(differences)),
            "paired_cohen_dz": (
                float(np.mean(differences)) / difference_sd
            ),
            "matched_pairs_sign_effect": (wins - losses) / nonzero,
            "nonzero_pairs": nonzero,
            "lower_energy_wins": wins,
            "higher_energy_losses": losses,
            "variant_lower_energy_wins": wins,
            "variant_higher_energy_losses": losses,
            "ties": ties,
            "exhaustive_bootstrap_95_percentile_lower": lower,
            "exhaustive_bootstrap_95_percentile_upper": upper,
            "exhaustive_bootstrap_resamples": count,
            "exact_two_sided_sign_flip_p": raw_p,
            "holm_adjusted_p": None,
            "holm_family_size": len(CONTRAST_SPECS),
        }
        for metric in diagnostic_metrics:
            values = paired_values(seed_rows, variant, reference, metric)
            row[f"paired_mean_{metric}_difference"] = float(np.mean(values))
        rows.append(row)
        raw_for_holm.append(raw_p)
    adjusted = locked.holm_adjust(raw_for_holm)
    for row, value in zip(rows, adjusted):
        if row["analysis_status"] == "evaluated":
            row["holm_adjusted_p"] = value
    assert len(rows) == len(CONTRAST_SPECS) == 12
    return rows


def diagnostic_pass(seed_rows, spec):
    candidate = spec["candidate"]
    reference = spec["reference"]
    early = float(
        np.mean(
            paired_values(
                seed_rows,
                candidate,
                reference,
                "first_10_mean_energy_per_site",
            )
        )
    )
    if spec["diagnostic"] == "original_early":
        return early < 0.0
    if spec["diagnostic"] == "candidate_early":
        return early < 0.0
    if spec["diagnostic"] == "pure_basis":
        gradient = float(
            np.mean(
                paired_values(
                    seed_rows,
                    candidate,
                    reference,
                    "first_10_mean_raw_gradient_l2",
                )
            )
        )
        update = float(
            np.mean(
                paired_values(
                    seed_rows,
                    candidate,
                    reference,
                    "first_10_mean_parameter_update_l2",
                )
            )
        )
        return early < 0.0 and gradient > 0.0 and update > 0.0
    centered = float(
        np.mean(
            paired_values(
                seed_rows,
                candidate,
                reference,
                "first_10_mean_abs_centered_local_energy_per_site",
            )
        )
    )
    abs_loss = float(
        np.mean(
            paired_values(
                seed_rows,
                candidate,
                reference,
                "first_10_mean_abs_loss",
            )
        )
    )
    return early < 0.0 and centered > 0.0 and abs_loss > 0.0


def blocked_decision(spec, reason):
    return {
        "name": spec["name"],
        "hypothesis": spec["hypothesis"],
        "candidate_arm_id": spec["candidate"],
        "reference_arm_id": spec["reference"],
        "analysis_status": "not_evaluable",
        "failure_reason": reason,
        "primary_improvement_energy_per_site": None,
        "candidate_lower_energy_wins": None,
        "paired_first_10_energy_improvement": None,
        "paired_first_10_raw_gradient_change": None,
        "paired_first_10_parameter_update_change": None,
        "paired_first_10_centered_signal_change": None,
        "paired_first_10_abs_loss_change": None,
        "diagnostic_pass": None,
        "diagnostic_summary": spec["diagnostic_summary"],
        "decision": "not_evaluable_due_nonfinite_or_incomplete_run",
        "supported_interpretation": spec["interpretation"],
    }


def build_hypothesis_decisions(seed_rows, status_rows, eligible):
    decisions = []
    for spec in DECISION_SPECS:
        candidate = spec["candidate"]
        reference = spec["reference"]
        if candidate not in eligible or reference not in eligible:
            decisions.append(
                blocked_decision(
                    spec, blocked_reason(status_rows, candidate, reference)
                )
            )
            continue
        decision = locked.make_hypothesis_decision(
            seed_rows,
            spec["hypothesis"],
            candidate,
            reference,
            diagnostic_pass(seed_rows, spec),
            spec["diagnostic_summary"],
            spec["interpretation"],
        )
        decisions.append(
            {
                "name": spec["name"],
                **{
                    key: value
                    for key, value in decision.items()
                    if key != "status"
                },
                "analysis_status": "evaluated",
                "failure_reason": "",
                "decision": decision["status"],
            }
        )
    return decisions


def build_budget_decisions(seed_rows, status_rows, eligible):
    rows = []
    for arm_id in ARM_IDS:
        if arm_id not in eligible:
            rows.append(
                {
                    "arm_id": arm_id,
                    "analysis_status": "not_evaluable",
                    "failure_reason": blocked_reason(
                        status_rows, arm_id, arm_id
                    ),
                    "mean_late_401_500_slope_per_step": None,
                    "slope_sd": None,
                    "bootstrap_95_lower": None,
                    "bootstrap_95_upper": None,
                    "bootstrap_resamples": None,
                    "descending_seeds": None,
                    "status": "not_evaluable_due_nonfinite_or_incomplete_run",
                }
            )
            continue
        slopes = [
            row["late_401_500_energy_slope_per_step"]
            for row in seed_rows
            if row["arm_id"] == arm_id
        ]
        lower, upper, count = locked.exhaustive_bootstrap_mean_interval(slopes)
        descending = int(np.sum(np.asarray(slopes) < 0.0))
        if upper < 0.0 and descending >= 2:
            status = "still_descending"
        elif lower > 0.0 and descending <= 1:
            status = "not_descending"
        else:
            status = "inconclusive"
        rows.append(
            {
                "arm_id": arm_id,
                "analysis_status": "evaluated",
                "failure_reason": "",
                "mean_late_401_500_slope_per_step": float(np.mean(slopes)),
                "slope_sd": float(np.std(slopes, ddof=1)),
                "bootstrap_95_lower": lower,
                "bootstrap_95_upper": upper,
                "bootstrap_resamples": count,
                "descending_seeds": descending,
                "status": status,
            }
        )
    return rows


def build_failure_rows(status_rows):
    return [row for row in status_rows if row["status"] != "complete_finite"]


def write_csv(path, rows):
    assert rows
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, figures, stem):
    for suffix in ("pdf", "svg", "png"):
        path = figures / f"{stem}.{suffix}"
        assert not path.exists()
        if suffix == "png":
            fig.savefig(path, dpi=600, bbox_inches="tight")
        else:
            fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_complete_energy(combined_rows, step_rows, eligible, figures):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for arm_id in eligible:
        for seed in SEEDS:
            rows = [
                row
                for row in combined_rows
                if row["arm_id"] == arm_id and row["seed"] == seed
            ]
            ax.plot(
                [row["step"] for row in rows],
                [row["energy_per_site"] for row in rows],
                color=locked.COLORS[arm_id],
                linewidth=0.45,
                alpha=0.25,
            )
        rows = [row for row in step_rows if row["arm_id"] == arm_id]
        steps = np.asarray([row["step"] for row in rows])
        means = np.asarray([row["energy_per_site_mean"] for row in rows])
        sds = np.asarray([row["energy_per_site_sd"] for row in rows])
        ax.plot(
            steps,
            means,
            color=locked.COLORS[arm_id],
            linestyle=locked.LINESTYLES[arm_id],
            linewidth=1.5,
            label=locked.ARM_LABELS[arm_id],
        )
        ax.fill_between(
            steps,
            means - sds,
            means + sds,
            color=locked.COLORS[arm_id],
            alpha=0.08,
        )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Energy per site")
    ax.legend(fontsize=6.5, ncol=2)
    ax.grid(alpha=0.22, linewidth=0.5)
    fig.tight_layout()
    save_figure(fig, figures, "figure-01-complete-arm-energy-curves")


def plot_complete_endpoints(seed_rows, eligible, figures):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    positions = np.arange(len(eligible))
    for seed in SEEDS:
        values = [
            next(
                row[PRIMARY_METRIC]
                for row in seed_rows
                if row["arm_id"] == arm_id and row["seed"] == seed
            )
            for arm_id in eligible
        ]
        ax.plot(
            positions,
            values,
            color="#7F7F7F",
            alpha=0.5,
            marker="o",
            markersize=3,
            linewidth=0.7,
        )
    for index, arm_id in enumerate(eligible):
        values = [
            row[PRIMARY_METRIC]
            for row in seed_rows
            if row["arm_id"] == arm_id
        ]
        mean, sd = locked.mean_sd(values)
        ax.errorbar(
            index,
            mean,
            yerr=sd,
            color=locked.COLORS[arm_id],
            marker="s",
            capsize=3,
            linewidth=1.4,
        )
    ax.set_xticks(
        positions,
        [locked.SHORT_LABELS[arm_id] for arm_id in eligible],
    )
    ax.set_ylabel("Trailing-10 mean energy per site")
    ax.grid(axis="y", alpha=0.22, linewidth=0.5)
    fig.tight_layout()
    save_figure(fig, figures, "figure-02-complete-arm-paired-endpoints")


def plot_complete_diagnostics(seed_rows, eligible, figures):
    panels = (
        ("first_10_mean_energy_per_site", "First-10 energy/site"),
        ("first_10_mean_energy_std_per_site", "First-10 local-energy SD/site"),
        ("first_10_mean_abs_loss", "First-10 |VMC loss|"),
        ("first_10_mean_raw_gradient_l2", "First-10 raw gradient L2"),
        ("first_10_mean_parameter_update_l2", "First-10 update L2"),
        ("late_401_500_energy_slope_per_step", "Energy slope, steps 401-500"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4))
    positions = np.arange(len(eligible))
    offsets = (-0.10, 0.0, 0.10)
    for axis, (metric, ylabel) in zip(axes.flat, panels):
        for index, arm_id in enumerate(eligible):
            values = [
                row[metric]
                for row in seed_rows
                if row["arm_id"] == arm_id
            ]
            mean, sd = locked.mean_sd(values)
            axis.errorbar(
                index,
                mean,
                yerr=sd,
                color=locked.COLORS[arm_id],
                marker="s",
                capsize=2,
                linewidth=1.0,
            )
            axis.scatter(
                [index + offset for offset in offsets],
                values,
                color=locked.COLORS[arm_id],
                s=8,
                alpha=0.55,
            )
        axis.set_xticks(positions, [str(index + 1) for index in positions])
        axis.set_ylabel(ylabel, fontsize=8)
        axis.grid(axis="y", alpha=0.22, linewidth=0.5)
    axes[1, 2].axhline(0.0, color="#666666", linewidth=0.7)
    axes[1, 1].set_xlabel("Eligible arm index")
    fig.tight_layout()
    save_figure(fig, figures, "figure-03-complete-arm-diagnostics")


def plot_failure_trace(all_completed_runs, status_rows, figures):
    failed_pairs = {
        (row["arm_id"], row["seed"]): row
        for row in status_rows
        if row["status"] == "completed_nonfinite"
    }
    assert failed_pairs
    failed_arms = {
        arm_id for arm_id, _ in failed_pairs
    }
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    panels = (
        ("energy_per_site", "Energy per site"),
        ("raw_gradient_l2", "Raw gradient L2"),
        ("mean_log_probability", "Mean log probability"),
        ("sample_mean_abs_magnetization", "Mean |magnetization|"),
    )
    for axis, (metric, ylabel) in zip(axes.flat, panels):
        for run in all_completed_runs:
            if run["arm_id"] not in failed_arms:
                continue
            rows = run["training"]
            values = np.asarray([row[metric] for row in rows], dtype=np.float64)
            axis.plot(
                [row["step"] for row in rows],
                values,
                linewidth=0.9,
                label=f"{run['arm_id']} seed {run['seed']}",
            )
            status = failed_pairs.get((run["arm_id"], run["seed"]))
            if status is not None:
                failure_step = status["first_nonfinite_step"]
                axis.axvline(
                    failure_step,
                    color="#D55E00",
                    linestyle=":",
                    linewidth=0.8,
                )
                last_finite = rows[failure_step - 2][metric]
                if finite(last_finite):
                    axis.scatter(
                        failure_step - 1,
                        last_finite,
                        color="#D55E00",
                        marker="x",
                        s=24,
                        zorder=4,
                    )
        axis.set_xlabel("Training step")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.22, linewidth=0.5)
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    save_figure(fig, figures, "figure-04-nonfinite-failure-trace")


def markdown_arm_table(arm_rows):
    lines = [
        "| Arm | Status | Finite/3 | Nonfinite | Incomplete | Trailing-10 energy/site, mean +/- SD |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in arm_rows:
        endpoint = (
            f"{row[PRIMARY_METRIC + '_mean']:.9f} +/- "
            f"{row[PRIMARY_METRIC + '_sd']:.9f}"
            if row["analysis_status"] == "eligible"
            else "not evaluable"
        )
        lines.append(
            f"| {row['arm_label']} | {row['analysis_status']} | "
            f"{row['complete_finite_runs']}/3 | "
            f"{row['completed_nonfinite_runs']} | {row['incomplete_runs']} | "
            f"{endpoint} |"
        )
    return "\n".join(lines)


def markdown_contrast_table(rows):
    lines = [
        "| Contrast | Status | Improvement | Wins/3 | Exact p | Holm p (12 slots) | Reason |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        if row["analysis_status"] == "evaluated":
            improvement = f"{row['paired_mean_improvement']:.9f}"
            wins = str(row["lower_energy_wins"])
            raw_p = f"{row['exact_two_sided_sign_flip_p']:.4f}"
            holm = f"{row['holm_adjusted_p']:.4f}"
        else:
            improvement = wins = raw_p = holm = "not evaluable"
        lines.append(
            f"| {row['variant_arm_id']} - {row['reference_arm_id']} | "
            f"{row['analysis_status']} | {improvement} | {wins} | {raw_p} | "
            f"{holm} | {row['failure_reason']} |"
        )
    return "\n".join(lines)


def markdown_decision_table(rows):
    lines = [
        "| Hypothesis | Candidate | Reference | Decision | Reason |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['candidate_arm_id']} | "
            f"{row['reference_arm_id']} | {row['decision']} | "
            f"{row['failure_reason']} |"
        )
    return "\n".join(lines)


def write_reports(
    output,
    status_rows,
    failure_rows,
    arm_rows,
    contrast_rows,
    decisions,
    eligible,
):
    arm_table = markdown_arm_table(arm_rows)
    contrast_table = markdown_contrast_table(contrast_rows)
    decision_table = markdown_decision_table(decisions)
    blocked_contrasts = sum(
        row["analysis_status"] == "not_evaluable" for row in contrast_rows
    )
    analysis_report = f"""# Failure-aware analysis report

## Evidence status

The locked seven-arm analysis is not valid because {len(failure_rows)} of 21 planned runs is nonfinite or incomplete. No run was retried, repaired, imputed, truncated, or replaced. The primary metric remains the mean energy per site over steps 491-500, and the paired unit remains the seed.

Six-arm statistics below are a post-hoc salvage analysis restricted to arms with all three finite planned seeds. The eligible arms are: {', '.join(eligible)}.

{arm_table}

## Declared paired contrasts

All 12 predeclared contrast slots are retained. {12 - blocked_contrasts} are evaluated and {blocked_contrasts} are explicitly blocked. Internally, blocked slots use p=1 only for the 12-slot Holm calculation; their reported raw and adjusted p-values remain undefined.

{contrast_table}

## Predeclared mechanism decisions

{decision_table}

## Interpretation boundary

A completed-nonfinite run is a training-stability observation, not a numeric endpoint. It is not ranked as worst, removed with `nanmean`, carried forward from its last finite step, or replaced by a retry. Complete-arm comparisons do not establish the failed arm's performance.

Allowed wording: under the frozen protocol, the named run became nonfinite at its recorded first failure step, so the arm endpoint and every contrast involving it are not evaluable.

Forbidden wording: the failed arm is generally worse, universally unstable, or assigned an energy represented by NaN.
"""
    stats_appendix = f"""# Statistics appendix

## Contract

- Primary metric: trailing-10 mean energy per site; lower is better.
- Unit: paired seed; n=3 for every evaluated contrast.
- Eligible arms: {len(eligible)} of 7.
- Evaluated contrasts: {12 - blocked_contrasts} of 12.
- Multiple comparisons: Holm over all 12 declared slots; blocked slots are not reported as tests.
- Descriptives: mean +/- sample SD and exhaustive 27-resample percentile intervals.
- Paired effects: raw delta, improvement, Cohen dz, matched-pairs sign effect, wins/losses/ties, and exact two-sided sign-flip p-value.
- No normality-based test is used because n=3 cannot diagnose normality.
- Training steps are autocorrelated diagnostics, not independent replicates.

## Arm validity and endpoints

{arm_table}

## Paired results

{contrast_table}

## Failure accounting

`run-validity.csv` contains all 21 planned units. `failure-summary.csv` records the finite prefix, first nonfinite step and fields, per-field first failure, artifact completion, and last finite energy for each failed unit. Failed-arm aggregate endpoint statistics are null.
"""
    figure_catalog = """# Figure catalog

## Figure 1: complete-arm energy curves

- Purpose: Show optimization dynamics only for arms with all three finite seeds.
- Caption: Thin lines are seeds; thick lines are means; ribbons are +/-1 sample SD. No smoothing is applied.
- Boundary: The failed arm is intentionally absent and is shown in Figure 4.

## Figure 2: complete-arm paired endpoints

- Purpose: Preserve seed pairing for the valid primary endpoint subset.
- Caption: Gray lines connect identical seeds; colored squares show mean +/-1 sample SD.
- Boundary: This is a post-hoc complete-arm subset, not the original seven-arm result.

## Figure 3: complete-arm diagnostics

- Purpose: Compare first-10 optimization signals and step-401-500 slopes.
- Caption: Points are seeds and bars are mean +/-1 sample SD.
- Boundary: These diagnostics do not rescue or rank the failed arm.

## Figure 4: nonfinite failure trace

- Purpose: Expose, rather than hide, the failed arm trajectory and first invalid step.
- Caption: Curves show all seeds of each failed arm. A vertical dotted line and x mark the first nonfinite step and the preceding finite value.
- Boundary: Pre-failure observations are diagnostic only; they do not define the trailing-10 endpoint.
"""
    (output / "analysis-report.md").write_text(analysis_report)
    (output / "stats-appendix.md").write_text(stats_appendix)
    (output / "figure-catalog.md").write_text(figure_catalog)


def build_provenance(experiment_dir, results_root):
    source_manifest_path = experiment_dir / "source_manifest.json"
    locked_analyzer_path = experiment_dir / "analyze_results.py"
    source_manifest = read_json(source_manifest_path)
    source_manifest_hash = sha256(source_manifest_path)
    locked_analyzer_hash = sha256(locked_analyzer_path)
    assert (
        source_manifest["isolated_runtime_files"]["analyze_results.py"]
        == locked_analyzer_hash
    )
    input_hashes = {
        str(path.relative_to(experiment_dir)): sha256(path)
        for path in sorted(results_root.rglob("*"))
        if path.is_file()
    }
    return {
        "analysis_type": "posthoc_failure_aware_complete_arm_subset",
        "result_set_id": RESULT_SET_ID,
        "training_source_manifest_path": str(
            source_manifest_path.relative_to(experiment_dir)
        ),
        "training_source_manifest_sha256": source_manifest_hash,
        "locked_analyzer_path": str(
            locked_analyzer_path.relative_to(experiment_dir)
        ),
        "locked_analyzer_sha256": locked_analyzer_hash,
        "posthoc_analyzer_path": str(Path(__file__).resolve()),
        "posthoc_analyzer_sha256": sha256(Path(__file__).resolve()),
        "input_artifact_sha256": input_hashes,
    }


def run_analysis(experiment_dir, results_root, output):
    provenance = build_provenance(experiment_dir, results_root)
    status_rows, complete_runs, all_completed_runs = collect_runs(
        experiment_dir, results_root
    )
    source_hashes = {
        row["source_manifest_sha256"]
        for row in status_rows
        if row["source_manifest_sha256"] is not None
    }
    assert source_hashes == {provenance["training_source_manifest_sha256"]}
    failure_rows = build_failure_rows(status_rows)
    assert failure_rows
    eligible = eligible_arms(status_rows)
    seed_rows = build_complete_seed_rows(complete_runs, eligible)
    arm_rows = build_arm_rows(seed_rows, status_rows, eligible)
    combined_rows = build_complete_training_rows(complete_runs, eligible)
    step_rows = build_complete_step_rows(combined_rows, eligible)
    contrast_rows = build_contrast_rows(
        seed_rows, status_rows, eligible
    )
    decisions = build_hypothesis_decisions(seed_rows, status_rows, eligible)
    budget_decisions = build_budget_decisions(
        seed_rows, status_rows, eligible
    )

    output.mkdir(parents=True, exist_ok=False)
    figures = output / "figures"
    figures.mkdir()
    write_csv(output / "run-validity.csv", status_rows)
    write_csv(output / "failure-summary.csv", failure_rows)
    write_csv(output / "arm-summary.csv", arm_rows)
    write_csv(output / "complete-arm-seed-summary.csv", seed_rows)
    write_csv(output / "complete-arm-step-summary.csv", step_rows)
    write_csv(output / "complete-arm-training.csv", combined_rows)
    write_csv(output / "declared-contrasts.csv", contrast_rows)
    write_csv(output / "hypothesis-decisions.csv", decisions)
    write_csv(output / "budget-decisions.csv", budget_decisions)

    numeric_summary = {
        "experiment": RESULT_SET_ID,
        "analysis_type": "posthoc_failure_aware_complete_arm_subset",
        "primary_metric": PRIMARY_METRIC,
        "metric_direction": "lower_is_better",
        "paired_unit": "seed",
        "planned_run_count": len(ARM_IDS) * len(SEEDS),
        "complete_finite_run_count": sum(
            row["status"] == "complete_finite" for row in status_rows
        ),
        "failed_run_count": len(failure_rows),
        "eligible_arms": eligible,
        "ineligible_arms": [arm for arm in ARM_IDS if arm not in eligible],
        "complete_arm_training_row_count": len(combined_rows),
        "declared_contrast_count": len(CONTRAST_SPECS),
        "evaluated_contrast_count": sum(
            row["analysis_status"] == "evaluated" for row in contrast_rows
        ),
        "holm_family_size": len(CONTRAST_SPECS),
        "run_validity": status_rows,
        "failure_summary": failure_rows,
        "arm_summary": arm_rows,
        "paired_contrasts": contrast_rows,
        "hypothesis_decisions": {
            row["name"]: row for row in decisions
        },
        "budget_decisions": budget_decisions,
        "decision_rule": {
            "supported_minimum_improvement": locked.SUPPORT_IMPROVEMENT,
            "unsupported_below_improvement": locked.UNSUPPORTED_IMPROVEMENT,
            "supported_minimum_wins": 2,
            "unsupported_maximum_wins": 1,
            "diagnostic_required_for_support": True,
            "failed_arm_decision": "not_evaluable",
        },
        "inference_limit": (
            "Post-hoc complete-arm subset; n=3 paired seeds; nonfinite "
            "runs are stability outcomes and not numeric endpoints"
        ),
    }
    with (output / "numeric-summary.json").open("x") as handle:
        json.dump(numeric_summary, handle, indent=2, sort_keys=True, allow_nan=False)
    with (output / "analysis-provenance.json").open("x") as handle:
        json.dump(provenance, handle, indent=2, sort_keys=True, allow_nan=False)

    plot_complete_energy(combined_rows, step_rows, eligible, figures)
    plot_complete_endpoints(seed_rows, eligible, figures)
    plot_complete_diagnostics(seed_rows, eligible, figures)
    plot_failure_trace(all_completed_runs, status_rows, figures)
    write_reports(
        output,
        status_rows,
        failure_rows,
        arm_rows,
        contrast_rows,
        decisions,
        eligible,
    )
    return numeric_summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main():
    args = parse_args()
    summary = run_analysis(EXPERIMENT_DIR, args.results_root, args.output)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
