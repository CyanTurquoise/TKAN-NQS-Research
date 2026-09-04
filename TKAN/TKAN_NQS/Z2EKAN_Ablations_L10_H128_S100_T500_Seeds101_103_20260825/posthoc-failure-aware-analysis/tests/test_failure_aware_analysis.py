import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


POSTHOC_DIR = Path(__file__).resolve().parents[1]
MODULE_PATH = POSTHOC_DIR / "analyze_failure_aware.py"
SPEC = importlib.util.spec_from_file_location("analyze_failure_aware", MODULE_PATH)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


END_ENERGIES = {
    "original_bspline_1branch": -0.50,
    "z2_1branch_dropin": -0.24,
    "z2_1branch_full": -0.30,
    "z2_5branch_full": -0.20,
    "z2_5branch_layernorm": -0.28,
    "z2_5branch_pure_basis": -0.31,
    "z2_5branch_marshall": -0.38,
}
SEED_JITTERS = {
    arm_id: (
        0.001 * (index + 1),
        -0.002 * (index + 1),
        0.003 * (index + 1),
    )
    for index, arm_id in enumerate(analysis.ARM_IDS)
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def training_rows(arm_id, seed, fail=False):
    arm_index = analysis.ARM_IDS.index(arm_id)
    seed_index = analysis.SEEDS.index(seed)
    first = 0.49 - 0.01 * arm_index
    final = END_ENERGIES[arm_id] + SEED_JITTERS[arm_id][seed_index]
    rows = []
    for step in range(1, analysis.STEPS + 1):
        fraction = (step - 1) / (analysis.STEPS - 1)
        energy = first + fraction * (final - first)
        row = {
            "step": step,
            "energy_per_site": energy,
            "energy_std_per_site": 0.01 + 0.001 * arm_index,
            "energy_imaginary_per_site": 0.0,
            "loss": 0.2 + 0.01 * arm_index,
            "mean_log_probability": -69.0 - 0.01 * step,
            "mean_abs_centered_local_energy_per_site": 0.02 + 0.002 * arm_index,
            "raw_gradient_l2": 2.0 + 0.3 * arm_index,
            "clipped_gradient_l2": 1.5 + 0.2 * arm_index,
            "gradient_max_abs": 0.5 + 0.1 * arm_index,
            "parameter_update_l2": 0.02 + 0.002 * arm_index,
            "sample_mean_spin": 0.001 * arm_index,
            "sample_mean_abs_magnetization": 0.08 + 0.002 * arm_index,
            "learning_rate": float(np.float32(analysis.LEARNING_RATE)),
            "step_seconds": 0.01 + 0.001 * arm_index,
        }
        if fail and step >= 201:
            for field in (
                "energy_per_site",
                "energy_std_per_site",
                "energy_imaginary_per_site",
                "loss",
                "mean_abs_centered_local_energy_per_site",
                "raw_gradient_l2",
                "clipped_gradient_l2",
                "gradient_max_abs",
                "parameter_update_l2",
            ):
                row[field] = float("nan")
            if step >= 202:
                row["mean_log_probability"] = float("nan")
                row["sample_mean_spin"] = -1.0
                row["sample_mean_abs_magnetization"] = 1.0
        rows.append(row)
    return rows


def create_run(experiment_dir, source_dependencies, arm_id, seed, fail=False):
    relative_run = (
        Path("results")
        / analysis.RESULT_SET_ID
        / arm_id
        / f"seed_{seed}"
    )
    run_dir = experiment_dir / relative_run
    checkpoint = run_dir / "checkpoint" / "model"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.with_suffix(".index").write_text("synthetic")
    (checkpoint.parent / "model.data-00000-of-00001").write_text("synthetic")

    counts = analysis.EXPECTED_PARAMETER_COUNTS[arm_id]
    protocol = analysis.experiment_protocol(
        arm_id=arm_id,
        seed=seed,
        model_class=analysis.ARM_CONFIGS[arm_id]["model_class"],
        parameter_count=counts["raw"],
        effective_parameter_count=counts["effective"],
        source_dependencies=source_dependencies,
    )
    protocol["runtime_environment"] = {
        "python": "3.12.3",
        "tensorflow": "2.21.0",
        "keras": "3.14.0",
        "cuda_visible_devices": "0",
        "physical_gpus": ["/physical_device:GPU:0"],
        "logical_gpus": ["/device:GPU:0"],
    }
    rows = training_rows(arm_id, seed, fail=fail)
    energies = np.asarray(
        [row["energy_per_site"] for row in rows], dtype=np.float64
    )
    first = rows[0]
    first_diagnostics = {
        field: first[field] for field in analysis.DIAGNOSTIC_FIELDS
    }
    result = {
        **protocol,
        "training_rows": analysis.STEPS,
        "first_step_diagnostics": first_diagnostics,
        "first_energy_per_site": first["energy_per_site"],
        "final_energy_per_site": rows[-1]["energy_per_site"],
        "best_energy_per_site": float(np.min(energies)),
        analysis.PRIMARY_METRIC: float(np.mean(energies[-10:])),
        "final_minus_first_energy_per_site": (
            rows[-1]["energy_per_site"] - first["energy_per_site"]
        ),
        "first_step_seconds": first["step_seconds"],
        "post_trace_mean_step_seconds": float(
            np.mean([row["step_seconds"] for row in rows[1:]])
        ),
        "training_seconds": float(
            np.sum([row["step_seconds"] for row in rows])
        ),
        "wall_seconds": float(
            np.sum([row["step_seconds"] for row in rows]) + 1.0
        ),
        "checkpoint": str(relative_run / "checkpoint" / "model"),
        "trainable_variable_devices": [
            "/job:localhost/replica:0/task:0/device:GPU:0"
        ],
    }
    (run_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True)
    )
    (run_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True)
    )
    write_csv(run_dir / "training.csv", rows)
    events = [
        {
            "event": "run_start",
            "arm_id": arm_id,
            "seed": seed,
        },
        *[
            {
                "event": "training_step",
                "arm_id": arm_id,
                "seed": seed,
                **row,
            }
            for row in rows
        ],
        {
            "event": "run_done",
            "arm_id": arm_id,
            "seed": seed,
            analysis.PRIMARY_METRIC: result[analysis.PRIMARY_METRIC],
        },
    ]
    (run_dir / "run.jsonl").write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events)
    )


def create_result_set(tmp_path):
    experiment_dir = tmp_path / "synthetic-experiment"
    experiment_dir.mkdir()
    locked_analyzer = experiment_dir / "analyze_results.py"
    locked_analyzer.write_text("# synthetic locked analyzer\n")
    manifest = {
        "isolated_runtime_files": {
            "analyze_results.py": sha256(locked_analyzer)
        }
    }
    manifest_path = experiment_dir / "source_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    source_dependencies = {
        "source_manifest_sha256": sha256(manifest_path),
        "paper": {"arxiv_id": "2410.00435v4"},
        "official_implementation": {
            "commit": "5608595e771131375499787d5d35533a1778e69a"
        },
        "verified_external_inputs": {
            f"external_{index}": f"hash_{index}" for index in range(7)
        },
        "verified_isolated_runtime_files": {
            f"runtime_{index}": f"hash_{index}" for index in range(7)
        },
    }
    for arm_id in analysis.ARM_IDS:
        for seed in analysis.SEEDS:
            create_run(
                experiment_dir,
                source_dependencies,
                arm_id,
                seed,
                fail=(arm_id == "z2_1branch_dropin" and seed == 102),
            )
    results_root = experiment_dir / "results" / analysis.RESULT_SET_ID
    return experiment_dir, results_root, manifest_path, locked_analyzer


def csv_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_exact_completed_nonfinite_classification(tmp_path):
    experiment_dir, results_root, _, _ = create_result_set(tmp_path)
    status_rows, complete_runs, completed_runs = analysis.collect_runs(
        experiment_dir, results_root
    )
    assert len(status_rows) == 21
    assert len(complete_runs) == 20
    assert len(completed_runs) == 21
    failed = next(
        row
        for row in status_rows
        if row["arm_id"] == "z2_1branch_dropin" and row["seed"] == 102
    )
    assert failed["status"] == "completed_nonfinite"
    assert failed["training_rows"] == 500
    assert failed["event_rows"] == 502
    assert failed["run_done_present"]
    assert failed["checkpoint_index_present"]
    assert failed["finite_prefix_rows"] == 200
    assert failed["last_finite_step"] == 200
    assert failed["first_nonfinite_step"] == 201
    assert failed["rows_with_any_nonfinite"] == 300
    assert failed["first_nonfinite_fields"].split(";") == [
        "energy_per_site",
        "energy_std_per_site",
        "energy_imaginary_per_site",
        "loss",
        "mean_abs_centered_local_energy_per_site",
        "raw_gradient_l2",
        "clipped_gradient_l2",
        "gradient_max_abs",
        "parameter_update_l2",
    ]
    by_field = json.loads(failed["first_nonfinite_step_by_field"])
    assert by_field["energy_per_site"] == 201
    assert by_field["mean_log_probability"] == 202
    assert by_field["learning_rate"] is None
    assert failed[analysis.PRIMARY_METRIC] is None


def test_output_bundle_keeps_failure_and_twelve_contrast_slots(tmp_path):
    experiment_dir, results_root, manifest_path, locked_analyzer = (
        create_result_set(tmp_path)
    )
    output = tmp_path / "posthoc-output"
    manifest_hash_before = sha256(manifest_path)
    analyzer_hash_before = sha256(locked_analyzer)
    summary = analysis.run_analysis(experiment_dir, results_root, output)

    assert sha256(manifest_path) == manifest_hash_before
    assert sha256(locked_analyzer) == analyzer_hash_before
    assert summary["planned_run_count"] == 21
    assert summary["complete_finite_run_count"] == 20
    assert summary["failed_run_count"] == 1
    assert summary["complete_arm_training_row_count"] == 9_000
    assert len(summary["eligible_arms"]) == 6
    assert summary["ineligible_arms"] == ["z2_1branch_dropin"]
    assert summary["declared_contrast_count"] == 12
    assert summary["evaluated_contrast_count"] == 9
    assert summary["holm_family_size"] == 12

    assert len(csv_rows(output / "run-validity.csv")) == 21
    assert len(csv_rows(output / "failure-summary.csv")) == 1
    assert len(csv_rows(output / "arm-summary.csv")) == 7
    assert len(csv_rows(output / "complete-arm-seed-summary.csv")) == 18
    assert len(csv_rows(output / "complete-arm-step-summary.csv")) == 3_000
    assert len(csv_rows(output / "complete-arm-training.csv")) == 9_000
    assert len(csv_rows(output / "declared-contrasts.csv")) == 12
    assert len(csv_rows(output / "hypothesis-decisions.csv")) == 7
    assert len(csv_rows(output / "budget-decisions.csv")) == 7

    contrasts = summary["paired_contrasts"]
    blocked = [
        row for row in contrasts if row["analysis_status"] == "not_evaluable"
    ]
    assert len(blocked) == 3
    assert {row["contrast"] for row in blocked} == {
        "z2_1branch_dropin_minus_original_bspline_1branch",
        "z2_1branch_dropin_minus_z2_5branch_full",
        "z2_1branch_full_minus_z2_1branch_dropin",
    }
    assert all("z2_1branch_dropin" in row["failure_reason"] for row in blocked)
    assert all(row["exact_two_sided_sign_flip_p"] is None for row in blocked)
    assert all(row["holm_adjusted_p"] is None for row in blocked)
    assert all(row["holm_family_size"] == 12 for row in contrasts)
    assert all(
        row["holm_adjusted_p"] is not None
        for row in contrasts
        if row["analysis_status"] == "evaluated"
    )
    expected_holm = analysis.locked.holm_adjust(
        [
            row["exact_two_sided_sign_flip_p"]
            if row["analysis_status"] == "evaluated"
            else 1.0
            for row in contrasts
        ]
    )
    np.testing.assert_allclose(
        [
            row["holm_adjusted_p"]
            for row in contrasts
            if row["analysis_status"] == "evaluated"
        ],
        [
            value
            for row, value in zip(contrasts, expected_holm)
            if row["analysis_status"] == "evaluated"
        ],
    )

    decisions = summary["hypothesis_decisions"]
    assert decisions["matched_branch_transform"]["decision"].startswith(
        "not_evaluable"
    )
    assert decisions["symmetry_consistency"]["decision"].startswith(
        "not_evaluable"
    )
    assert all(
        decisions[name]["analysis_status"] == "evaluated"
        for name in (
            "original_vs_full_onebranch",
            "branch_shape",
            "normalization",
            "input_multiplication",
            "initialization_sign",
        )
    )

    numeric = json.loads((output / "numeric-summary.json").read_text())
    assert numeric == summary
    provenance = json.loads((output / "analysis-provenance.json").read_text())
    assert provenance["training_source_manifest_sha256"] == manifest_hash_before
    assert provenance["locked_analyzer_sha256"] == analyzer_hash_before
    assert provenance["posthoc_analyzer_sha256"] == sha256(MODULE_PATH)
    assert len(provenance["input_artifact_sha256"]) == 21 * 6

    for report in (
        "analysis-report.md",
        "stats-appendix.md",
        "figure-catalog.md",
    ):
        text = (output / report).read_text()
        assert "not evaluable" in text.lower() or "failure" in text.lower()
    figures = sorted((output / "figures").iterdir())
    assert len(figures) == 12
    assert {path.suffix for path in figures} == {".pdf", ".svg", ".png"}
    assert all(path.stat().st_size > 0 for path in figures)


def test_missing_result_is_incomplete_without_endpoint_inference(tmp_path):
    experiment_dir, results_root, _, _ = create_result_set(tmp_path)
    run_dir = (
        results_root / "z2_5branch_full" / "seed_103"
    )
    (run_dir / "result.json").unlink()
    status, run = analysis.classify_run(
        experiment_dir,
        run_dir,
        "z2_5branch_full",
        103,
    )
    assert run is None
    assert status["status"] == "incomplete"
    assert status["training_rows"] == 500
    assert status["finite_prefix_rows"] == 500
    assert status[analysis.PRIMARY_METRIC] is None
    assert status["failure_reason"] == "missing_artifacts:result.json"
