"""Validate and analyze the locked seven-arm paired-seed ablation."""

import csv
import itertools
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from protocol import (
    ARM_CONFIGS,
    ARM_IDS,
    CONNECTED_CONFIGURATIONS_PER_STEP,
    EXPECTED_PARAMETER_COUNTS,
    LATTICE_SIZE,
    LEARNING_RATE,
    NUM_BONDS,
    NUM_SPINS,
    RESULT_SET_ID,
    SEEDS,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)


PROJECT = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT / "results" / RESULT_SET_ID
OUTPUT = PROJECT / "analysis-output"
FIGURES = OUTPUT / "figures"
PRIMARY_METRIC = "trailing_10_mean_energy_per_site"
SUPPORT_IMPROVEMENT = 0.05
UNSUPPORTED_IMPROVEMENT = 0.02

ARM_LABELS = {
    "original_bspline_1branch": "Original B-spline 1-branch",
    "z2_1branch_dropin": "Z2 1-branch drop-in",
    "z2_1branch_full": "Z2 1-branch full",
    "z2_5branch_full": "Z2 5-branch full",
    "z2_5branch_layernorm": "Z2 5-branch + LayerNorm",
    "z2_5branch_pure_basis": "Z2 5-branch ungated basis",
    "z2_5branch_marshall": "Z2 5-branch + Marshall",
}
SHORT_LABELS = {
    "original_bspline_1branch": "Original\nB-spline",
    "z2_1branch_dropin": "1-branch\ndrop-in",
    "z2_1branch_full": "1-branch\nfull Z2",
    "z2_5branch_full": "5-branch\nfull Z2",
    "z2_5branch_layernorm": "5-branch\nLayerNorm",
    "z2_5branch_pure_basis": "5-branch\nungated",
    "z2_5branch_marshall": "5-branch\nMarshall",
}
COLORS = {
    "original_bspline_1branch": "#000000",
    "z2_1branch_dropin": "#E69F00",
    "z2_1branch_full": "#56B4E9",
    "z2_5branch_full": "#0072B2",
    "z2_5branch_layernorm": "#009E73",
    "z2_5branch_pure_basis": "#CC79A7",
    "z2_5branch_marshall": "#D55E00",
}
LINESTYLES = {
    "original_bspline_1branch": "-",
    "z2_1branch_dropin": "--",
    "z2_1branch_full": "-.",
    "z2_5branch_full": ":",
    "z2_5branch_layernorm": "-",
    "z2_5branch_pure_basis": "--",
    "z2_5branch_marshall": "-.",
}

TRAINING_FIELDS = (
    "step",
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
    "learning_rate",
    "step_seconds",
)
NUMERIC_TRAINING_FIELDS = TRAINING_FIELDS[1:]
STEP_SUMMARY_METRICS = NUMERIC_TRAINING_FIELDS[:-1] + ("step_seconds",)
THRESHOLDS = (
    ("below_0", 0.0),
    ("below_minus_0_25", -0.25),
    ("below_minus_0_40", -0.40),
    ("below_minus_0_50", -0.50),
)

CONTRAST_SPECS = (
    *tuple(
        (
            f"{arm_id}_minus_original_bspline_1branch",
            arm_id,
            "original_bspline_1branch",
            "z2_vs_original",
        )
        for arm_id in ARM_IDS[1:]
    ),
    *tuple(
        (
            f"{arm_id}_minus_z2_5branch_full",
            arm_id,
            "z2_5branch_full",
            "mechanism_vs_fivebranch_full",
        )
        for arm_id in (
            "z2_1branch_dropin",
            "z2_1branch_full",
            "z2_5branch_layernorm",
            "z2_5branch_pure_basis",
            "z2_5branch_marshall",
        )
    ),
    (
        "z2_1branch_full_minus_z2_1branch_dropin",
        "z2_1branch_full",
        "z2_1branch_dropin",
        "symmetry_consistency",
    ),
)


def read_json(path):
    return json.loads(path.read_text())


def read_training(path):
    rows = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == TRAINING_FIELDS
        for row in reader:
            rows.append(
                {
                    "step": int(row["step"]),
                    **{
                        field: float(row[field])
                        for field in NUMERIC_TRAINING_FIELDS
                    },
                }
            )
    return rows


def mean_sd(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.mean(values)), float(np.std(values, ddof=1))


def exhaustive_bootstrap_mean_interval(differences):
    differences = np.asarray(differences, dtype=np.float64)
    means = np.asarray(
        [
            np.mean(differences[list(indices)])
            for indices in itertools.product(
                range(len(differences)), repeat=len(differences)
            )
        ],
        dtype=np.float64,
    )
    lower, upper = np.quantile(means, (0.025, 0.975))
    return float(lower), float(upper), len(means)


def exact_sign_flip_pvalue(differences):
    differences = np.asarray(differences, dtype=np.float64)
    observed = abs(float(np.mean(differences)))
    permuted = np.asarray(
        [
            abs(float(np.mean(differences * signs)))
            for signs in itertools.product(
                (-1.0, 1.0), repeat=len(differences)
            )
        ],
        dtype=np.float64,
    )
    return float(np.mean(permuted >= observed))


def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def first_crossing_step(training, threshold):
    crossings = [
        row["step"]
        for row in training
        if row["energy_per_site"] < threshold
    ]
    return crossings[0] if crossings else None


def late_energy_slope(training):
    rows = training[400:500]
    return float(
        np.polyfit(
            [row["step"] for row in rows],
            [row["energy_per_site"] for row in rows],
            1,
        )[0]
    )


def validate_run(run):
    arm_id = run["arm_id"]
    seed = run["seed"]
    run_dir = run["run_dir"]
    protocol = run["protocol"]
    result = run["result"]
    training = run["training"]
    events = run["events"]

    assert set(run_dir.iterdir()) == {
        run_dir / "checkpoint",
        run_dir / "protocol.json",
        run_dir / "result.json",
        run_dir / "run.jsonl",
        run_dir / "training.csv",
    }
    assert arm_id in ARM_IDS
    assert seed in SEEDS
    assert len(training) == STEPS
    assert [row["step"] for row in training] == list(range(1, STEPS + 1))
    assert np.all(
        np.isfinite(
            [
                row[field]
                for row in training
                for field in NUMERIC_TRAINING_FIELDS
            ]
        )
    )
    assert all(row["energy_std_per_site"] >= 0.0 for row in training)
    assert all(
        row["mean_abs_centered_local_energy_per_site"] >= 0.0
        for row in training
    )
    assert all(row["raw_gradient_l2"] >= 0.0 for row in training)
    assert all(row["clipped_gradient_l2"] >= 0.0 for row in training)
    assert all(row["gradient_max_abs"] >= 0.0 for row in training)
    assert all(row["parameter_update_l2"] >= 0.0 for row in training)
    assert all(row["step_seconds"] > 0.0 for row in training)
    assert all(
        row["clipped_gradient_l2"] <= row["raw_gradient_l2"] + 1e-6
        for row in training
    )
    assert all(np.isclose(row["learning_rate"], LEARNING_RATE) for row in training)

    runtime = protocol["runtime_environment"]
    assert runtime["cuda_visible_devices"] == "0"
    assert runtime["physical_gpus"] == ["/physical_device:GPU:0"]
    assert runtime["logical_gpus"] == ["/device:GPU:0"]
    assert runtime["python"]
    assert runtime["tensorflow"]
    assert runtime["keras"]
    dependencies = protocol["source_dependencies"]
    assert set(dependencies) == {
        "source_manifest_sha256",
        "paper",
        "official_implementation",
        "verified_external_inputs",
        "verified_isolated_runtime_files",
    }
    assert dependencies["paper"]["arxiv_id"] == "2410.00435v4"
    assert (
        dependencies["official_implementation"]["commit"]
        == "5608595e771131375499787d5d35533a1778e69a"
    )
    assert len(dependencies["verified_external_inputs"]) == 7
    assert len(dependencies["verified_isolated_runtime_files"]) == 7

    counts = EXPECTED_PARAMETER_COUNTS[arm_id]
    expected_protocol = experiment_protocol(
        arm_id=arm_id,
        seed=seed,
        model_class=ARM_CONFIGS[arm_id]["model_class"],
        parameter_count=counts["raw"],
        effective_parameter_count=counts["effective"],
        source_dependencies=dependencies,
    )
    expected_protocol["runtime_environment"] = runtime
    assert protocol == expected_protocol
    assert all(result[key] == value for key, value in protocol.items())
    assert set(result) == set(protocol) | {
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
    assert result["training_rows"] == STEPS
    energies = np.asarray(
        [row["energy_per_site"] for row in training], dtype=np.float64
    )
    assert np.isclose(result["first_energy_per_site"], energies[0])
    assert np.isclose(result["final_energy_per_site"], energies[-1])
    assert np.isclose(result["best_energy_per_site"], np.min(energies))
    assert np.isclose(result[PRIMARY_METRIC], np.mean(energies[-10:]))
    assert np.isclose(
        result["final_minus_first_energy_per_site"], energies[-1] - energies[0]
    )
    assert np.isclose(result["first_step_seconds"], training[0]["step_seconds"])
    assert np.isclose(
        result["post_trace_mean_step_seconds"],
        np.mean([row["step_seconds"] for row in training[1:]]),
    )
    assert np.isclose(
        result["training_seconds"],
        np.sum([row["step_seconds"] for row in training]),
    )
    assert result["wall_seconds"] >= result["training_seconds"]
    diagnostic_keys = (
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
    assert set(result["first_step_diagnostics"]) == set(diagnostic_keys)
    assert all(
        np.isclose(result["first_step_diagnostics"][key], training[0][key])
        for key in diagnostic_keys
    )
    assert result["trainable_variable_devices"]
    assert all(
        "GPU:0" in device for device in result["trainable_variable_devices"]
    )
    checkpoint = PROJECT / result["checkpoint"]
    assert checkpoint.with_suffix(".index").is_file()
    assert len(list(checkpoint.parent.glob("model.data-*-of-*"))) == 1
    assert not (run_dir / "evaluation.csv").exists()

    assert len(events) == STEPS + 2
    assert events[0]["event"] == "run_start"
    assert events[0]["arm_id"] == arm_id
    assert events[0]["seed"] == seed
    training_events = events[1:-1]
    assert all(event["event"] == "training_step" for event in training_events)
    assert [event["step"] for event in training_events] == list(
        range(1, STEPS + 1)
    )
    for event, row in zip(training_events, training):
        assert event["arm_id"] == arm_id
        assert event["seed"] == seed
        assert all(np.isclose(event[field], row[field]) for field in TRAINING_FIELDS)
    assert events[-1]["event"] == "run_done"
    assert events[-1]["arm_id"] == arm_id
    assert events[-1]["seed"] == seed


def collect_runs():
    assert {entry.name for entry in RESULTS_ROOT.iterdir()} == set(ARM_IDS)
    runs = []
    for arm_id in ARM_IDS:
        arm_dir = RESULTS_ROOT / arm_id
        assert {entry.name for entry in arm_dir.iterdir()} == {
            f"seed_{seed}" for seed in SEEDS
        }
        for seed in SEEDS:
            run_dir = arm_dir / f"seed_{seed}"
            run = {
                "arm_id": arm_id,
                "seed": seed,
                "run_dir": run_dir,
                "protocol": read_json(run_dir / "protocol.json"),
                "result": read_json(run_dir / "result.json"),
                "training": read_training(run_dir / "training.csv"),
                "events": [
                    json.loads(line)
                    for line in (run_dir / "run.jsonl").read_text().splitlines()
                ],
            }
            validate_run(run)
            runs.append(run)
    assert len(runs) == len(ARM_IDS) * len(SEEDS)
    assert len(
        {
            run["protocol"]["source_dependencies"]["source_manifest_sha256"]
            for run in runs
        }
    ) == 1
    return runs


def build_seed_rows(runs):
    seed_rows = []
    for run in runs:
        arm_id = run["arm_id"]
        training = run["training"]
        result = run["result"]
        first_10 = training[:10]
        row = {
            "arm_id": arm_id,
            "arm_label": ARM_LABELS[arm_id],
            "seed": run["seed"],
            "parameter_count": result["parameter_count"],
            "effective_parameter_count": result["effective_parameter_count"],
            "first_energy_per_site": result["first_energy_per_site"],
            "final_energy_per_site": result["final_energy_per_site"],
            "best_energy_per_site": result["best_energy_per_site"],
            PRIMARY_METRIC: result[PRIMARY_METRIC],
            "first_10_mean_energy_per_site": float(
                np.mean([item["energy_per_site"] for item in first_10])
            ),
            "first_10_mean_energy_std_per_site": float(
                np.mean([item["energy_std_per_site"] for item in first_10])
            ),
            "first_10_mean_abs_loss": float(
                np.mean([abs(item["loss"]) for item in first_10])
            ),
            "first_10_mean_abs_centered_local_energy_per_site": float(
                np.mean(
                    [
                        item["mean_abs_centered_local_energy_per_site"]
                        for item in first_10
                    ]
                )
            ),
            "first_10_mean_raw_gradient_l2": float(
                np.mean([item["raw_gradient_l2"] for item in first_10])
            ),
            "first_10_mean_clipped_gradient_l2": float(
                np.mean([item["clipped_gradient_l2"] for item in first_10])
            ),
            "first_10_mean_parameter_update_l2": float(
                np.mean([item["parameter_update_l2"] for item in first_10])
            ),
            "late_401_500_energy_slope_per_step": late_energy_slope(training),
            "training_seconds": result["training_seconds"],
            "wall_seconds": result["wall_seconds"],
            "post_trace_mean_step_seconds": result[
                "post_trace_mean_step_seconds"
            ],
        }
        for key, threshold in THRESHOLDS:
            row[f"first_step_{key}"] = first_crossing_step(training, threshold)
        for key, value in result["first_step_diagnostics"].items():
            row[f"step_1_{key}"] = value
        seed_rows.append(row)
    return seed_rows


ARM_SUMMARY_METRICS = (
    "first_energy_per_site",
    "final_energy_per_site",
    "best_energy_per_site",
    PRIMARY_METRIC,
    "first_10_mean_energy_per_site",
    "first_10_mean_energy_std_per_site",
    "first_10_mean_abs_loss",
    "first_10_mean_abs_centered_local_energy_per_site",
    "first_10_mean_raw_gradient_l2",
    "first_10_mean_clipped_gradient_l2",
    "first_10_mean_parameter_update_l2",
    "late_401_500_energy_slope_per_step",
    "training_seconds",
    "wall_seconds",
    "post_trace_mean_step_seconds",
)


def build_arm_rows(seed_rows):
    arm_rows = []
    for arm_id in ARM_IDS:
        rows = [row for row in seed_rows if row["arm_id"] == arm_id]
        assert len(rows) == len(SEEDS)
        parameter_counts = {row["parameter_count"] for row in rows}
        effective_counts = {row["effective_parameter_count"] for row in rows}
        assert len(parameter_counts) == 1
        assert len(effective_counts) == 1
        summary = {
            "arm_id": arm_id,
            "arm_label": ARM_LABELS[arm_id],
            "n_seeds": len(rows),
            "parameter_count": parameter_counts.pop(),
            "effective_parameter_count": effective_counts.pop(),
        }
        for metric in ARM_SUMMARY_METRICS:
            mean, sd = mean_sd([row[metric] for row in rows])
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_sd"] = sd
        lower, upper, count = exhaustive_bootstrap_mean_interval(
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


def build_step_rows(combined_rows):
    grouped = {
        (arm_id, step): []
        for arm_id in ARM_IDS
        for step in range(1, STEPS + 1)
    }
    for row in combined_rows:
        grouped[(row["arm_id"], row["step"])].append(row)
    step_rows = []
    for arm_id in ARM_IDS:
        for step in range(1, STEPS + 1):
            rows = grouped[(arm_id, step)]
            assert len(rows) == len(SEEDS)
            summary = {
                "arm_id": arm_id,
                "arm_label": ARM_LABELS[arm_id],
                "step": step,
                "n_seeds": len(rows),
            }
            for metric in STEP_SUMMARY_METRICS:
                mean, sd = mean_sd([row[metric] for row in rows])
                summary[f"{metric}_mean"] = mean
                summary[f"{metric}_sd"] = sd
            step_rows.append(summary)
    return step_rows


def paired_values(seed_rows, variant_arm_id, reference_arm_id, metric):
    by_arm_seed = {
        (row["arm_id"], row["seed"]): row for row in seed_rows
    }
    return np.asarray(
        [
            by_arm_seed[(variant_arm_id, seed)][metric]
            - by_arm_seed[(reference_arm_id, seed)][metric]
            for seed in SEEDS
        ],
        dtype=np.float64,
    )


def build_contrast_rows(seed_rows):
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
    contrast_rows = []
    for contrast_id, variant, reference, family in CONTRAST_SPECS:
        differences = paired_values(
            seed_rows, variant, reference, PRIMARY_METRIC
        )
        lower, upper, count = exhaustive_bootstrap_mean_interval(differences)
        difference_sd = float(np.std(differences, ddof=1))
        wins = int(np.sum(differences < 0.0))
        losses = int(np.sum(differences > 0.0))
        ties = int(np.sum(differences == 0.0))
        nonzero = wins + losses
        row = {
            "contrast": contrast_id,
            "family": family,
            "variant_arm_id": variant,
            "reference_arm_id": reference,
            "n_pairs": len(SEEDS),
            "seed_101_difference": float(differences[0]),
            "seed_102_difference": float(differences[1]),
            "seed_103_difference": float(differences[2]),
            "paired_mean_difference": float(np.mean(differences)),
            "paired_mean_improvement": float(-np.mean(differences)),
            "paired_difference_sd": difference_sd,
            "paired_median_difference": float(np.median(differences)),
            "paired_cohen_dz": float(np.mean(differences)) / difference_sd,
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
            "exact_two_sided_sign_flip_p": exact_sign_flip_pvalue(differences),
        }
        for metric in diagnostic_metrics:
            values = paired_values(seed_rows, variant, reference, metric)
            row[f"paired_mean_{metric}_difference"] = float(np.mean(values))
        contrast_rows.append(row)
    adjusted = holm_adjust(
        [row["exact_two_sided_sign_flip_p"] for row in contrast_rows]
    )
    for row, value in zip(contrast_rows, adjusted):
        row["holm_adjusted_p"] = value
    return contrast_rows


def build_tables(runs):
    seed_rows = build_seed_rows(runs)
    combined_rows = []
    for run in runs:
        for row in run["training"]:
            combined_rows.append(
                {
                    "arm_id": run["arm_id"],
                    "arm_label": ARM_LABELS[run["arm_id"]],
                    "seed": run["seed"],
                    **row,
                }
            )
    arm_rows = build_arm_rows(seed_rows)
    step_rows = build_step_rows(combined_rows)
    contrast_rows = build_contrast_rows(seed_rows)
    assert len(seed_rows) == 21
    assert len(arm_rows) == 7
    assert len(step_rows) == 3_500
    assert len(contrast_rows) == 12
    assert len(combined_rows) == 10_500
    return seed_rows, arm_rows, step_rows, contrast_rows, combined_rows


def mechanism_status(improvement, wins, diagnostic_pass):
    if improvement < UNSUPPORTED_IMPROVEMENT or wins <= 1:
        return "unsupported"
    if improvement >= SUPPORT_IMPROVEMENT and wins >= 2 and diagnostic_pass:
        return "supported"
    return "inconclusive"


def make_hypothesis_decision(
    seed_rows,
    hypothesis,
    candidate,
    reference,
    diagnostic_pass,
    diagnostic_summary,
    supported_interpretation,
):
    primary = paired_values(seed_rows, candidate, reference, PRIMARY_METRIC)
    early_energy = paired_values(
        seed_rows,
        candidate,
        reference,
        "first_10_mean_energy_per_site",
    )
    raw_gradient = paired_values(
        seed_rows,
        candidate,
        reference,
        "first_10_mean_raw_gradient_l2",
    )
    parameter_update = paired_values(
        seed_rows,
        candidate,
        reference,
        "first_10_mean_parameter_update_l2",
    )
    centered_signal = paired_values(
        seed_rows,
        candidate,
        reference,
        "first_10_mean_abs_centered_local_energy_per_site",
    )
    abs_loss = paired_values(
        seed_rows,
        candidate,
        reference,
        "first_10_mean_abs_loss",
    )
    improvement = float(-np.mean(primary))
    wins = int(np.sum(primary < 0.0))
    return {
        "hypothesis": hypothesis,
        "candidate_arm_id": candidate,
        "reference_arm_id": reference,
        "primary_improvement_energy_per_site": improvement,
        "candidate_lower_energy_wins": wins,
        "paired_first_10_energy_improvement": float(-np.mean(early_energy)),
        "paired_first_10_raw_gradient_change": float(np.mean(raw_gradient)),
        "paired_first_10_parameter_update_change": float(
            np.mean(parameter_update)
        ),
        "paired_first_10_centered_signal_change": float(
            np.mean(centered_signal)
        ),
        "paired_first_10_abs_loss_change": float(np.mean(abs_loss)),
        "diagnostic_pass": bool(diagnostic_pass),
        "diagnostic_summary": diagnostic_summary,
        "status": mechanism_status(improvement, wins, diagnostic_pass),
        "supported_interpretation": supported_interpretation,
    }


def build_hypothesis_decisions(seed_rows):
    def change(candidate, reference, metric):
        return float(
            np.mean(paired_values(seed_rows, candidate, reference, metric))
        )

    original_dropin_early = change(
        "original_bspline_1branch",
        "z2_1branch_dropin",
        "first_10_mean_energy_per_site",
    )
    original_full_early = change(
        "original_bspline_1branch",
        "z2_1branch_full",
        "first_10_mean_energy_per_site",
    )
    one_five_early = change(
        "z2_1branch_full",
        "z2_5branch_full",
        "first_10_mean_energy_per_site",
    )
    normalization_early = change(
        "z2_5branch_layernorm",
        "z2_5branch_full",
        "first_10_mean_energy_per_site",
    )
    pure_early = change(
        "z2_5branch_pure_basis",
        "z2_5branch_full",
        "first_10_mean_energy_per_site",
    )
    pure_gradient = change(
        "z2_5branch_pure_basis",
        "z2_5branch_full",
        "first_10_mean_raw_gradient_l2",
    )
    pure_update = change(
        "z2_5branch_pure_basis",
        "z2_5branch_full",
        "first_10_mean_parameter_update_l2",
    )
    marshall_early = change(
        "z2_5branch_marshall",
        "z2_5branch_full",
        "first_10_mean_energy_per_site",
    )
    marshall_centered = change(
        "z2_5branch_marshall",
        "z2_5branch_full",
        "first_10_mean_abs_centered_local_energy_per_site",
    )
    marshall_loss = change(
        "z2_5branch_marshall",
        "z2_5branch_full",
        "first_10_mean_abs_loss",
    )
    symmetry_early = change(
        "z2_1branch_full",
        "z2_1branch_dropin",
        "first_10_mean_energy_per_site",
    )

    return [
        make_hypothesis_decision(
            seed_rows,
            "matched_gated_ekan_branch_penalty",
            "original_bspline_1branch",
            "z2_1branch_dropin",
            original_dropin_early < 0.0,
            "One branch and 2-to-2 dimensions are matched; the diagnostic requires lower first-10 energy for the original branch.",
            "The gated Z2-EKAN branch transform hinders the matched drop-in recurrence within this budget.",
        ),
        make_hypothesis_decision(
            seed_rows,
            "original_advantage_over_full_onebranch",
            "original_bspline_1branch",
            "z2_1branch_full",
            original_full_early < 0.0,
            "The diagnostic requires lower first-10 energy for the original; whole-model symmetry and effective capacity remain different.",
            "The full one-branch Z2 design underperforms the original within this budget, with symmetry and capacity still confounded.",
        ),
        make_hypothesis_decision(
            seed_rows,
            "fivebranch_shape_hindrance",
            "z2_1branch_full",
            "z2_5branch_full",
            one_five_early < 0.0,
            "Both arms use full Z2 and the same gated EKAN basis; the diagnostic requires lower first-10 energy for one branch.",
            "The five-branch 4-to-8 recurrent shape hinders performance relative to the one-branch 2-to-2 full-Z2 shape.",
        ),
        make_hypothesis_decision(
            seed_rows,
            "missing_layernorm_hindrance",
            "z2_5branch_layernorm",
            "z2_5branch_full",
            normalization_early < 0.0,
            "The structural change is the pair-tied Z2 LayerNorm; the diagnostic requires lower first-10 energy.",
            "Missing Z2-compatible LayerNorm hinders the five-branch model within this budget.",
        ),
        make_hypothesis_decision(
            seed_rows,
            "multiplicative_x_gate_hindrance",
            "z2_5branch_pure_basis",
            "z2_5branch_full",
            pure_early < 0.0 and pure_gradient > 0.0 and pure_update > 0.0,
            "The diagnostic requires lower first-10 energy plus larger raw-gradient and parameter-update norms after removing the x multiplier.",
            "The multiplicative x gate suppresses useful early optimization signal and hinders the five-branch model.",
        ),
        make_hypothesis_decision(
            seed_rows,
            "missing_marshall_phase_hindrance",
            "z2_5branch_marshall",
            "z2_5branch_full",
            marshall_early < 0.0
            and marshall_centered > 0.0
            and marshall_loss > 0.0,
            "The diagnostic requires lower first-10 energy and larger centered-local-energy and absolute-loss signals.",
            "Missing exact Marshall phase structure traps the standard five-branch model near a weak-signal state.",
        ),
        make_hypothesis_decision(
            seed_rows,
            "branch_only_symmetry_inconsistency_hindrance",
            "z2_1branch_full",
            "z2_1branch_dropin",
            symmetry_early < 0.0,
            "The structural change closes Z2 through the recurrence and heads; the diagnostic requires lower first-10 energy.",
            "Constraining only the branch while leaving the recurrence unrestricted hinders the one-branch model.",
        ),
    ]


def build_budget_decisions(seed_rows):
    decisions = []
    for arm_id in ARM_IDS:
        slopes = [
            row["late_401_500_energy_slope_per_step"]
            for row in seed_rows
            if row["arm_id"] == arm_id
        ]
        lower, upper, count = exhaustive_bootstrap_mean_interval(slopes)
        descending = int(np.sum(np.asarray(slopes) < 0.0))
        if upper < 0.0 and descending >= 2:
            status = "still_descending"
        elif lower > 0.0 and descending <= 1:
            status = "not_descending"
        else:
            status = "inconclusive"
        decisions.append(
            {
                "arm_id": arm_id,
                "mean_late_401_500_slope_per_step": float(np.mean(slopes)),
                "slope_sd": float(np.std(slopes, ddof=1)),
                "bootstrap_95_lower": lower,
                "bootstrap_95_upper": upper,
                "bootstrap_resamples": count,
                "descending_seeds": descending,
                "status": status,
            }
        )
    return decisions


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, stem):
    paths = [FIGURES / f"{stem}.{suffix}" for suffix in ("pdf", "svg", "png")]
    assert not any(path.exists() for path in paths)
    fig.savefig(paths[0], bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    fig.savefig(paths[2], dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_energy_curves(combined_rows, step_rows):
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for arm_id in ARM_IDS:
        for seed in SEEDS:
            rows = [
                row
                for row in combined_rows
                if row["arm_id"] == arm_id and row["seed"] == seed
            ]
            ax.plot(
                [row["step"] for row in rows],
                [row["energy_per_site"] for row in rows],
                color=COLORS[arm_id],
                linestyle=LINESTYLES[arm_id],
                linewidth=0.55,
                alpha=0.18,
            )
        rows = [row for row in step_rows if row["arm_id"] == arm_id]
        steps = np.asarray([row["step"] for row in rows])
        means = np.asarray([row["energy_per_site_mean"] for row in rows])
        sds = np.asarray([row["energy_per_site_sd"] for row in rows])
        ax.fill_between(
            steps,
            means - sds,
            means + sds,
            color=COLORS[arm_id],
            alpha=0.08,
            linewidth=0.0,
        )
        ax.plot(
            steps,
            means,
            color=COLORS[arm_id],
            linestyle=LINESTYLES[arm_id],
            linewidth=1.7,
            label=ARM_LABELS[arm_id],
        )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Energy per site")
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    save_figure(fig, "figure-01-energy-curves")


def plot_paired_endpoints(seed_rows):
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    positions = np.arange(len(ARM_IDS))
    for seed in SEEDS:
        values = [
            next(
                row[PRIMARY_METRIC]
                for row in seed_rows
                if row["arm_id"] == arm_id and row["seed"] == seed
            )
            for arm_id in ARM_IDS
        ]
        ax.plot(
            positions,
            values,
            color="#7F7F7F",
            linewidth=0.8,
            alpha=0.55,
            marker="o",
            markersize=3,
        )
    for index, arm_id in enumerate(ARM_IDS):
        values = [
            row[PRIMARY_METRIC]
            for row in seed_rows
            if row["arm_id"] == arm_id
        ]
        mean, sd = mean_sd(values)
        ax.errorbar(
            index,
            mean,
            yerr=sd,
            color=COLORS[arm_id],
            marker="s",
            markersize=5,
            capsize=3,
            linewidth=1.5,
            zorder=4,
        )
    ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARM_IDS])
    ax.set_ylabel("Trailing-10 mean energy per site")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    save_figure(fig, "figure-02-paired-endpoints")


def plot_early_signal_and_slopes(seed_rows):
    panels = (
        ("first_10_mean_energy_per_site", "First-10 energy/site"),
        ("first_10_mean_energy_std_per_site", "First-10 local-energy SD/site"),
        ("first_10_mean_abs_loss", "First-10 |VMC loss|"),
        ("first_10_mean_raw_gradient_l2", "First-10 raw gradient L2"),
        ("first_10_mean_parameter_update_l2", "First-10 update L2"),
        (
            "late_401_500_energy_slope_per_step",
            "Energy slope, steps 401-500",
        ),
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4))
    positions = np.arange(len(ARM_IDS))
    seed_offsets = (-0.10, 0.0, 0.10)
    for axis, (metric, ylabel) in zip(axes.flat, panels):
        for index, arm_id in enumerate(ARM_IDS):
            rows = [row for row in seed_rows if row["arm_id"] == arm_id]
            values = [row[metric] for row in rows]
            mean, sd = mean_sd(values)
            axis.errorbar(
                index,
                mean,
                yerr=sd,
                color=COLORS[arm_id],
                marker="s",
                markersize=4,
                capsize=2,
                linewidth=1.1,
                zorder=3,
            )
            axis.scatter(
                [index + offset for offset in seed_offsets],
                values,
                s=8,
                color=COLORS[arm_id],
                alpha=0.55,
                zorder=2,
            )
        axis.set_xticks(positions, [str(index + 1) for index in positions])
        axis.set_ylabel(ylabel, fontsize=8)
        axis.grid(axis="y", alpha=0.23, linewidth=0.5)
    axes[1, 2].axhline(0.0, color="#666666", linewidth=0.7)
    axes[1, 1].set_xlabel("Arm index in protocol order")
    fig.tight_layout()
    save_figure(fig, "figure-03-early-signal-and-late-slopes")


def plot_runtime(seed_rows):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
    positions = np.arange(len(ARM_IDS))
    panels = (
        ("training_seconds", "Training time (s)"),
        ("post_trace_mean_step_seconds", "Post-trace time per step (s)"),
    )
    for axis, (metric, ylabel) in zip(axes, panels):
        for seed in SEEDS:
            values = [
                next(
                    row[metric]
                    for row in seed_rows
                    if row["arm_id"] == arm_id and row["seed"] == seed
                )
                for arm_id in ARM_IDS
            ]
            axis.plot(
                positions,
                values,
                color="#7F7F7F",
                linewidth=0.7,
                alpha=0.5,
                marker="o",
                markersize=2.5,
            )
        for index, arm_id in enumerate(ARM_IDS):
            values = [
                row[metric]
                for row in seed_rows
                if row["arm_id"] == arm_id
            ]
            mean, sd = mean_sd(values)
            axis.errorbar(
                index,
                mean,
                yerr=sd,
                color=COLORS[arm_id],
                marker="s",
                markersize=4,
                capsize=2,
                linewidth=1.2,
                zorder=3,
            )
        axis.set_xticks(positions, [str(index + 1) for index in positions])
        axis.set_xlabel("Arm index in protocol order")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    save_figure(fig, "figure-04-runtime")


def markdown_arm_table(arm_rows):
    lines = [
        "| Arm | Raw | Effective | Trailing-10 energy/site, mean +/- SD | First-10 energy/site | Late slope/step | Training seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in arm_rows:
        lines.append(
            f"| {row['arm_label']} | {row['parameter_count']} | "
            f"{row['effective_parameter_count']} | "
            f"{row[PRIMARY_METRIC + '_mean']:.9f} +/- "
            f"{row[PRIMARY_METRIC + '_sd']:.9f} | "
            f"{row['first_10_mean_energy_per_site_mean']:.9f} | "
            f"{row['late_401_500_energy_slope_per_step_mean']:.3e} | "
            f"{row['training_seconds_mean']:.3f} |"
        )
    return "\n".join(lines)


def markdown_contrast_table(contrast_rows):
    lines = [
        "| Variant - reference | Mean delta | Improvement | Cohen dz | Sign effect | Wins/3 | Exact p | Holm p | Bootstrap 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in contrast_rows:
        lines.append(
            f"| {row['variant_arm_id']} - {row['reference_arm_id']} | "
            f"{row['paired_mean_difference']:.9f} | "
            f"{row['paired_mean_improvement']:.9f} | "
            f"{row['paired_cohen_dz']:.4f} | "
            f"{row['matched_pairs_sign_effect']:.3f} | "
            f"{row['lower_energy_wins']} | "
            f"{row['exact_two_sided_sign_flip_p']:.4f} | "
            f"{row['holm_adjusted_p']:.4f} | "
            f"[{row['exhaustive_bootstrap_95_percentile_lower']:.9f}, "
            f"{row['exhaustive_bootstrap_95_percentile_upper']:.9f}] |"
        )
    return "\n".join(lines)


def decision_mapping(decisions):
    names = {
        "matched_gated_ekan_branch_penalty": "matched_branch_transform",
        "original_advantage_over_full_onebranch": "original_vs_full_onebranch",
        "fivebranch_shape_hindrance": "branch_shape",
        "missing_layernorm_hindrance": "normalization",
        "multiplicative_x_gate_hindrance": "input_multiplication",
        "missing_marshall_phase_hindrance": "initialization_sign",
        "branch_only_symmetry_inconsistency_hindrance": "symmetry_consistency",
    }
    return {
        names[row["hypothesis"]]: {**row, "decision": row["status"]}
        for row in decisions
    }


def markdown_decision_table(decision_map):
    lines = [
        "| Hypothesis | Candidate | Reference | Improvement | Wins/3 | Diagnostic | Decision |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for name, row in decision_map.items():
        lines.append(
            f"| {name} | {row['candidate_arm_id']} | "
            f"{row['reference_arm_id']} | "
            f"{row['primary_improvement_energy_per_site']:.9f} | "
            f"{row['candidate_lower_energy_wins']} | "
            f"{row['diagnostic_pass']} | {row['decision']} |"
        )
    return "\n".join(lines)


def markdown_budget_table(budget_decisions):
    lines = [
        "| Arm | Mean slope 401-500 | Bootstrap 95% interval | Descending seeds | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for row in budget_decisions:
        lines.append(
            f"| {ARM_LABELS[row['arm_id']]} | "
            f"{row['mean_late_401_500_slope_per_step']:.3e} | "
            f"[{row['bootstrap_95_lower']:.3e}, "
            f"{row['bootstrap_95_upper']:.3e}] | "
            f"{row['descending_seeds']} | {row['status']} |"
        )
    return "\n".join(lines)


def markdown_threshold_table(arm_rows):
    lines = [
        "| Arm | E<0 | E<-0.25 | E<-0.40 | E<-0.50 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in arm_rows:
        values = []
        for key, _ in THRESHOLDS:
            count = row[f"{key}_crossed_seeds"]
            mean_step = row[f"{key}_mean_step_among_crossed"]
            values.append(
                f"{count}/3 at mean step {mean_step:.1f}"
                if mean_step is not None
                else "0/3"
            )
        lines.append(f"| {row['arm_label']} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_reports(
    arm_rows,
    contrast_rows,
    decision_map,
    budget_decisions,
):
    arm_table = markdown_arm_table(arm_rows)
    contrast_table = markdown_contrast_table(contrast_rows)
    decision_table = markdown_decision_table(decision_map)
    budget_table = markdown_budget_table(budget_decisions)
    threshold_table = markdown_threshold_table(arm_rows)
    best = min(arm_rows, key=lambda row: row[f"{PRIMARY_METRIC}_mean"])
    supported = [
        (name, row)
        for name, row in decision_map.items()
        if row["decision"] == "supported"
    ]
    supported_text = (
        "\n".join(
            f"- **{name}:** {row['supported_interpretation']}"
            for name, row in supported
        )
        if supported
        else "- No tested mechanism passed all predeclared support gates."
    )
    claims = []
    for name, row in decision_map.items():
        claims.append(
            "\n".join(
                [
                    f"- Claim: {name} is {row['decision']} within the 500-step budget.",
                    "  - Source evidence: `seed-summary.csv`, `paired-contrasts.csv`, and the early diagnostics.",
                    f"  - Allowed wording: The predeclared decision was {row['decision']} with a paired improvement of {row['primary_improvement_energy_per_site']:.9f} energy/site and {row['candidate_lower_energy_wins']}/3 candidate wins.",
                    "  - Forbidden stronger wording: This mechanism is universally causal, statistically established, or sufficient outside this protocol.",
                    "  - Uncertainty: Only three paired seeds and one lattice/training protocol were tested.",
                    "  - Next check: Increase the paired seed count for any mechanism selected for follow-up.",
                    f"  - Decision: {row['decision']}",
                ]
            )
        )

    analysis_report = f"""# Analysis report

## Question and evidence

This analysis asks which predeclared architectural mechanism explains Z2-EKAN-TKAN performance relative to the literal one-branch B-spline TKAN-NQS. Lower energy is better. The primary metric is the mean energy per site over steps 491-500, and the independent paired unit is the seed.

All 21 runs are present: seven arms by seeds 101-103. Each run has 500 ordered finite training rows, one JSON-lines event per update, a locked protocol, a result record, and a TensorFlow checkpoint. Training rows are repeated observations and are not treated as independent replicates.

## Primary descriptive result

{arm_table}

The lowest observed seed-mean endpoint is {best['arm_label']} at {best[PRIMARY_METRIC + '_mean']:.9f} energy/site. This ranking is descriptive at n=3.

## Paired contrasts

Negative deltas favor the named variant; positive improvements favor it.

{contrast_table}

The exact two-sided sign-flip test has minimum attainable p=0.25 for three nonzero same-direction pairs. Holm adjustment covers all 12 declared contrasts. The exhaustive 27-resample intervals are discrete sensitivity summaries.

## Predeclared mechanism decisions

{decision_table}

Supported explanations, if any:

{supported_text}

A mechanism is supported only with at least 0.05/site paired improvement, at least two candidate wins, and its predicted diagnostic. It is unsupported below 0.02/site or with at most one win; other cases are inconclusive.

## Thresholds and remaining budget

{threshold_table}

{budget_table}

A `still_descending` label requires the complete exhaustive slope interval below zero and at least two descending seeds. It means the 500-step endpoint is not a convergence estimate; it does not predict the eventual ranking.

## Interpretation boundary

The paired protocol controls seed, optimizer, samples, steps, Hamiltonian, and complete local-energy evaluation. Parameter count, effective equivariant capacity, initialization/sign convention, and branch geometry are intentionally changed by particular ablations. With three seeds, decisions are finite-budget screening outcomes rather than population-level causal findings.

## Claim Candidates

{chr(10).join(claims)}
"""

    stats_appendix = f"""# Statistics appendix

## Analysis contract

- Primary metric: trailing-10 mean energy per site; lower is better.
- Paired unit: seed; n=3 pairs per contrast.
- Comparison family: all 12 predeclared contrasts; Holm correction is applied jointly.
- Descriptives: mean +/- sample SD across seeds and exhaustive 27-resample percentile intervals.
- Effects: raw paired delta, paired improvement, paired Cohen dz, and matched-pairs sign effect.

## Descriptive statistics

{arm_table}

## Paired statistics

{contrast_table}

The exact test enumerates all 2^3 sign assignments and counts absolute paired means at least as large as observed. Paired Cohen dz is the paired mean delta divided by its sample SD. The sign effect is `(lower-energy wins - higher-energy losses) / nonzero pairs`, so +1 favors the variant.

## Assumptions and limits

- No normality-based test is used; three paired differences cannot diagnose normality.
- The 500 within-run updates are autocorrelated diagnostics, not replicates.
- Exact p-values are coarse, and Cohen dz is unstable at n=3.
- Exhaustive bootstrap intervals are discrete and are not strong coverage guarantees.
- Threshold-crossing steps and slopes are secondary diagnostics without additional hypothesis tests.
- Runtime is execution-specific and not a hardware-independent complexity estimate.
- Raw and effective parameter counts differ under equivariant projection.

## Artifact QA

- Runs: 21/21.
- Rows: 500/run and 10,500 total.
- Lattice: L=10, 100 spins, periodic J1=1 and J2=0.
- Per update: 100 samples, 200 bonds, 20,000 connected configurations in one scoring call.
- Optimizer: Adam at 0.0005 with elementwise gradients clipped to [-10, 10].
- Fixed grids; no final evaluation.
"""

    figure_catalog = f"""# Figure catalog

## Figure 1: energy trajectories

- Filenames: `figures/figure-01-energy-curves.pdf`, `.svg`, `.png`.
- Purpose: Show optimization dynamics and seed dispersion for all arms.
- Data: `combined-training.csv` and `step-summary.csv`.
- Caption: Thin lines are three seed trajectories; thick lines are seed means; ribbons are +/-1 SD (n=3). No smoothing is applied.
- Observation: Compare escape time, trajectory ordering, and whether late curves remain descending.
- Implication: Endpoint claims use paired seeds; individual steps are diagnostic only.
- Caveat: Three-seed ribbons are unstable.

## Figure 2: paired endpoints

- Filenames: `figures/figure-02-paired-endpoints.pdf`, `.svg`, `.png`.
- Purpose: Preserve seed pairing in the primary endpoint comparison.
- Data: `seed-summary.csv`.
- Caption: Gray lines connect identical seeds; squares and bars are mean +/-1 SD. Lower is better.
- Observation: The observed lowest mean is {best['arm_label']}.
- Implication: Directional consistency is visible without treating steps as replicates.
- Caveat: n=3 prevents a stable winner claim.

## Figure 3: early VMC signal and late slopes

- Filenames: `figures/figure-03-early-signal-and-late-slopes.pdf`, `.svg`, `.png`.
- Purpose: Test weak-start, normalization, x-gate, sign, and remaining-budget explanations.
- Data: first-10 diagnostics and per-seed slopes over steps 401-500 from `seed-summary.csv`.
- Caption: Points are seeds; squares and bars are mean +/-1 SD. The slope panel includes zero as a reference.
- Observation: Read early energy, local-energy dispersion, absolute loss, gradient and update norms together with late descent.
- Implication: A mechanism decision requires both endpoint improvement and its predicted diagnostic.
- Caveat: Diagnostic association is not causal proof.

## Figure 4: runtime

- Filenames: `figures/figure-04-runtime.pdf`, `.svg`, `.png`.
- Purpose: Show total and post-trace computational cost.
- Data: `seed-summary.csv`.
- Caption: Gray lines connect seeds; squares and bars are mean +/-1 SD on the locked GPU-visible process setup.
- Observation: Separate tracing overhead from steady per-step cost.
- Implication: A performance improvement can be judged alongside measured execution cost.
- Caveat: Runtime is specific to these executions.
"""

    with (OUTPUT / "analysis-report.md").open("x") as handle:
        handle.write(analysis_report)
    with (OUTPUT / "stats-appendix.md").open("x") as handle:
        handle.write(stats_appendix)
    with (OUTPUT / "figure-catalog.md").open("x") as handle:
        handle.write(figure_catalog)


def main():
    runs = collect_runs()
    seed_rows, arm_rows, step_rows, contrast_rows, combined_rows = build_tables(
        runs
    )
    decisions = build_hypothesis_decisions(seed_rows)
    decision_map = decision_mapping(decisions)
    budget_decisions = build_budget_decisions(seed_rows)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    write_csv(OUTPUT / "combined-training.csv", combined_rows)
    write_csv(OUTPUT / "seed-summary.csv", seed_rows)
    write_csv(OUTPUT / "arm-summary.csv", arm_rows)
    write_csv(OUTPUT / "step-summary.csv", step_rows)
    write_csv(OUTPUT / "paired-contrasts.csv", contrast_rows)

    numeric_summary = {
        "experiment": RESULT_SET_ID,
        "primary_metric": PRIMARY_METRIC,
        "metric_direction": "lower_is_better",
        "paired_unit": "seed",
        "seeds": list(SEEDS),
        "arm_order": list(ARM_IDS),
        "run_count": len(runs),
        "training_row_count": len(combined_rows),
        "thresholds": {key: value for key, value in THRESHOLDS},
        "arm_summary": arm_rows,
        "paired_contrasts": contrast_rows,
        "hypothesis_decisions": decision_map,
        "budget_decisions": budget_decisions,
        "decision_rule": {
            "supported_minimum_improvement": SUPPORT_IMPROVEMENT,
            "unsupported_below_improvement": UNSUPPORTED_IMPROVEMENT,
            "supported_minimum_wins": 2,
            "unsupported_maximum_wins": 1,
            "diagnostic_required_for_support": True,
        },
        "inference_limit": (
            "n=3 paired seeds; exact tests are coarse and exhaustive "
            "bootstrap intervals are descriptive"
        ),
    }
    with (OUTPUT / "numeric-summary.json").open("x") as handle:
        json.dump(numeric_summary, handle, indent=2, sort_keys=True)

    plot_energy_curves(combined_rows, step_rows)
    plot_paired_endpoints(seed_rows)
    plot_early_signal_and_slopes(seed_rows)
    plot_runtime(seed_rows)
    write_reports(arm_rows, contrast_rows, decision_map, budget_decisions)
    print(json.dumps(numeric_summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
