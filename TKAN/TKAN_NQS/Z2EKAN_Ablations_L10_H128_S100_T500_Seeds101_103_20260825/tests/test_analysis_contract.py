import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import analyze_results  # noqa: E402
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


PRIMARY_METRIC = "trailing_10_mean_energy_per_site"
REFERENCE_ARM = "z2_5branch_full"
END_ENERGIES = {
    "original_bspline_1branch": -0.50,
    "z2_1branch_dropin": -0.24,
    "z2_1branch_full": -0.30,
    "z2_5branch_full": -0.20,
    "z2_5branch_layernorm": -0.205,
    "z2_5branch_pure_basis": -0.27,
    "z2_5branch_marshall": -0.32,
}
FIRST_ENERGIES = {
    "original_bspline_1branch": 0.49,
    "z2_1branch_dropin": 0.47,
    "z2_1branch_full": 0.42,
    "z2_5branch_full": 0.4998,
    "z2_5branch_layernorm": 0.48,
    "z2_5branch_pure_basis": 0.45,
    "z2_5branch_marshall": 0.20,
}
FIRST_CENTERED_SIGNALS = {
    "original_bspline_1branch": 0.0200,
    "z2_1branch_dropin": 0.0100,
    "z2_1branch_full": 0.0300,
    "z2_5branch_full": 0.0004,
    "z2_5branch_layernorm": 0.0200,
    "z2_5branch_pure_basis": 0.0400,
    "z2_5branch_marshall": 0.0600,
}
SEED_JITTERS = {
    "original_bspline_1branch": (0.000, 0.010, -0.010),
    "z2_1branch_dropin": (0.006, -0.004, 0.002),
    "z2_1branch_full": (-0.002, 0.008, -0.006),
    "z2_5branch_full": (0.004, -0.008, 0.010),
    "z2_5branch_layernorm": (0.001, -0.006, 0.008),
    "z2_5branch_pure_basis": (-0.005, 0.004, -0.009),
    "z2_5branch_marshall": (-0.010, 0.003, -0.004),
}


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def training_rows(arm_id, seed):
    seed_index = SEEDS.index(seed)
    jitter = SEED_JITTERS[arm_id][seed_index]
    first = FIRST_ENERGIES[arm_id] + 0.1 * jitter
    final = END_ENERGIES[arm_id] + jitter
    centered = FIRST_CENTERED_SIGNALS[arm_id]
    arm_index = ARM_IDS.index(arm_id)
    rows = []
    for step in range(1, STEPS + 1):
        fraction = (step - 1) / (STEPS - 1)
        energy = first + fraction * (final - first)
        rows.append(
            {
                "step": step,
                "energy_per_site": energy,
                "energy_std_per_site": 0.01 + 0.001 * arm_index,
                "energy_imaginary_per_site": 0.0,
                "loss": (20.0 * centered) / (1.0 + 0.01 * (step - 1)),
                "mean_log_probability": -69.0 - 0.01 * arm_index,
                "mean_abs_centered_local_energy_per_site": (
                    centered / (1.0 + 0.005 * (step - 1))
                ),
                "raw_gradient_l2": 100.0 * centered + 0.1,
                "clipped_gradient_l2": 80.0 * centered + 0.1,
                "gradient_max_abs": 10.0 * centered + 0.01,
                "parameter_update_l2": 2.0 * centered + 0.001,
                "sample_mean_spin": 0.001 * arm_index,
                "sample_mean_abs_magnetization": 0.08 + 0.002 * arm_index,
                "learning_rate": float(np.float32(LEARNING_RATE)),
                "step_seconds": 0.01 + 0.001 * arm_index,
            }
        )
    return rows


def create_synthetic_result_set(root):
    source_dependencies = {
        "source_manifest_sha256": "synthetic-source-manifest",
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
    for arm_id in ARM_IDS:
        counts = EXPECTED_PARAMETER_COUNTS[arm_id]
        for seed in SEEDS:
            run_dir = root / arm_id / f"seed_{seed}"
            checkpoint = run_dir / "checkpoint" / "model"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.with_suffix(".index").write_text("synthetic")
            (checkpoint.parent / "model.data-00000-of-00001").write_text(
                "synthetic"
            )

            protocol = experiment_protocol(
                arm_id=arm_id,
                seed=seed,
                model_class=ARM_CONFIGS[arm_id]["model_class"],
                parameter_count=counts["raw"],
                effective_parameter_count=counts["effective"],
                source_dependencies=source_dependencies,
            )
            protocol["runtime_environment"] = {
                "python": "3.12.0",
                "tensorflow": "2.19.0",
                "keras": "3.10.0",
                "cuda_visible_devices": "0",
                "physical_gpus": ["/physical_device:GPU:0"],
                "logical_gpus": ["/device:GPU:0"],
            }
            rows = training_rows(arm_id, seed)
            energies = np.asarray(
                [row["energy_per_site"] for row in rows], dtype=np.float64
            )
            first = rows[0]
            diagnostics = {
                key: first[key]
                for key in (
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
            }
            result = {
                **protocol,
                "training_rows": STEPS,
                "first_step_diagnostics": diagnostics,
                "first_energy_per_site": first["energy_per_site"],
                "final_energy_per_site": rows[-1]["energy_per_site"],
                "best_energy_per_site": float(np.min(energies)),
                PRIMARY_METRIC: float(np.mean(energies[-10:])),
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
                "checkpoint": str(checkpoint),
                "trainable_variable_devices": ["/device:GPU:0"],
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
                    "lattice_size": 10,
                    "units": 128,
                    "samples_per_step": 100,
                    "steps": STEPS,
                    "learning_rate": LEARNING_RATE,
                    "runtime_environment": protocol["runtime_environment"],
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
                    PRIMARY_METRIC: result[PRIMARY_METRIC],
                    "final_energy_per_site": result[
                        "final_energy_per_site"
                    ],
                    "best_energy_per_site": result[
                        "best_energy_per_site"
                    ],
                    "training_seconds": result["training_seconds"],
                },
            ]
            (run_dir / "run.jsonl").write_text(
                "".join(json.dumps(event, sort_keys=True) + "\n" for event in events)
            )


def configure_synthetic_paths(tmp_path, monkeypatch):
    results = tmp_path / "results" / RESULT_SET_ID
    output = tmp_path / "analysis-output"
    create_synthetic_result_set(results)
    monkeypatch.setattr(analyze_results, "RESULTS_ROOT", results)
    monkeypatch.setattr(analyze_results, "OUTPUT", output)
    monkeypatch.setattr(analyze_results, "FIGURES", output / "figures")
    return results, output


def expected_contrast_pairs():
    original = "original_bspline_1branch"
    pairs = {(arm_id, original) for arm_id in ARM_IDS[1:]}
    pairs.update(
        (arm_id, REFERENCE_ARM)
        for arm_id in ARM_IDS[1:]
        if arm_id != REFERENCE_ARM
    )
    pairs.add(("z2_1branch_full", "z2_1branch_dropin"))
    return pairs


def test_exact_small_sample_statistics():
    differences = np.asarray([1.0, 2.0, 3.0])
    lower, upper, count = analyze_results.exhaustive_bootstrap_mean_interval(
        differences
    )
    exhaustive_means = np.asarray(
        [
            np.mean([differences[i], differences[j], differences[k]])
            for i in range(3)
            for j in range(3)
            for k in range(3)
        ]
    )
    expected_lower, expected_upper = np.quantile(
        exhaustive_means, (0.025, 0.975)
    )
    assert count == 27
    assert lower == expected_lower
    assert upper == expected_upper
    assert analyze_results.exact_sign_flip_pvalue(differences) == 0.25
    np.testing.assert_allclose(
        analyze_results.holm_adjust([0.01, 0.04, 0.03, 0.20]),
        [0.04, 0.09, 0.09, 0.20],
    )


def test_complete_collection_tables_decisions_and_output_bundle(
    tmp_path, monkeypatch
):
    results, output = configure_synthetic_paths(tmp_path, monkeypatch)
    runs = analyze_results.collect_runs()
    assert len(runs) == len(ARM_IDS) * len(SEEDS) == 21
    assert {
        (run["arm_id"], run["seed"]) for run in runs
    } == set(zip(np.repeat(ARM_IDS, len(SEEDS)), SEEDS * len(ARM_IDS)))
    assert all(len(run["training"]) == STEPS for run in runs)

    (
        seed_rows,
        arm_rows,
        step_rows,
        contrast_rows,
        combined_rows,
    ) = analyze_results.build_tables(runs)
    assert len(seed_rows) == 21
    assert len(arm_rows) == 7
    assert len(step_rows) == 7 * 500
    assert len(contrast_rows) == 12
    assert len(combined_rows) == 7 * 3 * 500
    assert {
        (row["variant_arm_id"], row["reference_arm_id"])
        for row in contrast_rows
    } == expected_contrast_pairs()

    primary_by_arm_seed = {
        (row["arm_id"], row["seed"]): row[PRIMARY_METRIC]
        for row in seed_rows
    }
    raw_pvalues = []
    for row in contrast_rows:
        differences = np.asarray(
            [
                primary_by_arm_seed[(row["variant_arm_id"], seed)]
                - primary_by_arm_seed[(row["reference_arm_id"], seed)]
                for seed in SEEDS
            ]
        )
        np.testing.assert_allclose(
            [row[f"seed_{seed}_difference"] for seed in SEEDS], differences
        )
        assert row["paired_mean_difference"] == pytest.approx(
            np.mean(differences)
        )
        assert row["paired_difference_sd"] == pytest.approx(
            np.std(differences, ddof=1)
        )
        assert row["paired_cohen_dz"] == pytest.approx(
            np.mean(differences) / np.std(differences, ddof=1)
        )
        assert row["lower_energy_wins"] == int(np.sum(differences < 0.0))
        assert row["higher_energy_losses"] == int(np.sum(differences > 0.0))
        assert row["ties"] == int(np.sum(differences == 0.0))
        lower, upper, count = (
            analyze_results.exhaustive_bootstrap_mean_interval(differences)
        )
        assert row["exhaustive_bootstrap_95_percentile_lower"] == lower
        assert row["exhaustive_bootstrap_95_percentile_upper"] == upper
        assert row["exhaustive_bootstrap_resamples"] == count == 27
        raw_p = analyze_results.exact_sign_flip_pvalue(differences)
        assert row["exact_two_sided_sign_flip_p"] == raw_p
        raw_pvalues.append(raw_p)
    np.testing.assert_allclose(
        [row["holm_adjusted_p"] for row in contrast_rows],
        analyze_results.holm_adjust(raw_pvalues),
    )

    analyze_results.main()
    csv_paths = sorted(output.glob("*.csv"))
    json_paths = sorted(output.glob("*.json"))
    report_paths = sorted(output.glob("*.md"))
    assert len(csv_paths) == 5
    assert len(json_paths) == 1
    assert len(report_paths) == 3
    csv_row_counts = []
    for path in csv_paths:
        with path.open(newline="") as handle:
            csv_row_counts.append(len(list(csv.DictReader(handle))))
    assert sorted(csv_row_counts) == [7, 12, 21, 3_500, 10_500]

    numeric_summary = json.loads(json_paths[0].read_text())
    decisions = numeric_summary["hypothesis_decisions"]
    assert decisions["initialization_sign"]["decision"] == "supported"
    assert decisions["normalization"]["decision"] == "unsupported"
    assert decisions["input_multiplication"]["decision"] == "supported"
    assert all(path.read_text().strip() for path in report_paths)

    figure_paths = sorted((output / "figures").iterdir())
    assert len(figure_paths) == 12
    assert {path.suffix for path in figure_paths} == {".pdf", ".svg", ".png"}
    figure_stems = {
        suffix: {path.stem for path in figure_paths if path.suffix == suffix}
        for suffix in (".pdf", ".svg", ".png")
    }
    assert all(len(stems) == 4 for stems in figure_stems.values())
    assert figure_stems[".pdf"] == figure_stems[".svg"]
    assert figure_stems[".pdf"] == figure_stems[".png"]
    assert all(path.stat().st_size > 0 for path in figure_paths)

    incomplete = results / ARM_IDS[0] / f"seed_{SEEDS[0]}" / "training.csv"
    lines = incomplete.read_text().splitlines()
    incomplete.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(AssertionError):
        analyze_results.collect_runs()
