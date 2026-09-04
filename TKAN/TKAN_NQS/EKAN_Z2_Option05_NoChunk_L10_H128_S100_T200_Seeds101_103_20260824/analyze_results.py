"""Create the predeclared paired-seed analysis and scientific figures."""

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
    GRID_UPDATE_STEPS,
    LATTICE_SIZE,
    LEARNING_RATE,
    NUM_BONDS,
    RESULT_SET_ID,
    SEEDS,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
)


PROJECT = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT / "results" / RESULT_SET_ID
OUTPUT = PROJECT / "analysis-output"
FIGURES = OUTPUT / "figures"
PRIMARY_METRIC = "trailing_10_mean_energy_per_site"

ARM_LABELS = {
    "baseline_option05": "Option 5 baseline",
    "dropin_z2_ekan": "Drop-in Z2 EKAN",
    "full_z2_ekan": "Full Z2 EKAN",
}
COLORS = {
    "baseline_option05": "#000000",
    "dropin_z2_ekan": "#0072B2",
    "full_z2_ekan": "#D55E00",
}
LINESTYLES = {
    "baseline_option05": "-",
    "dropin_z2_ekan": "--",
    "full_z2_ekan": ":",
}


def read_json(path):
    return json.loads(path.read_text())


def read_training(path):
    rows = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "step": int(row["step"]),
                    "energy_per_site": float(row["energy_per_site"]),
                    "energy_std_per_site": float(row["energy_std_per_site"]),
                    "energy_imaginary_per_site": float(
                        row["energy_imaginary_per_site"]
                    ),
                    "loss": float(row["loss"]),
                    "mean_log_probability": float(row["mean_log_probability"]),
                    "learning_rate": float(row["learning_rate"]),
                    "grid_updated": row["grid_updated"] == "True",
                    "grid_update_seconds": float(row["grid_update_seconds"]),
                    "step_seconds": float(row["step_seconds"]),
                }
            )
    return rows


def validate_run(run):
    arm_id = run["arm_id"]
    seed = run["seed"]
    protocol = run["protocol"]
    result = run["result"]
    training = run["training"]
    events = run["events"]

    assert protocol["experiment"] == RESULT_SET_ID
    assert protocol["arm_id"] == arm_id
    assert protocol["seed"] == seed
    assert protocol["lattice_size"] == LATTICE_SIZE
    assert protocol["units"] == UNITS
    assert protocol["samples_per_step"] == TRAIN_SAMPLES
    assert protocol["steps"] == STEPS
    assert protocol["learning_rate"] == LEARNING_RATE
    assert protocol["optimizer"] == "Adam"
    assert protocol["gradient_clipping"] == {
        "method": "elementwise_clip_by_value",
        "minimum": -10.0,
        "maximum": 10.0,
    }
    assert protocol["j1"] == 1.0
    assert protocol["j2"] == 0.0
    assert protocol["num_bonds"] == NUM_BONDS
    assert protocol["sample_calls_per_step"] == 1
    assert protocol["local_energy_model_calls_per_step"] == 1
    assert (
        protocol["connected_configurations_per_step"]
        == CONNECTED_CONFIGURATIONS_PER_STEP
    )
    assert protocol["primary_metric"] == PRIMARY_METRIC
    assert len(training) == STEPS
    assert [row["step"] for row in training] == list(range(1, STEPS + 1))
    expected_grid_steps = list(ARM_CONFIGS[arm_id]["grid_update_steps"])
    actual_grid_steps = [
        row["step"] for row in training if row["grid_updated"]
    ]
    assert protocol["grid_update_steps"] == expected_grid_steps
    assert (
        protocol["grid_update_variant"]
        == ARM_CONFIGS[arm_id]["grid_update_variant"]
    )
    assert actual_grid_steps == expected_grid_steps
    assert result["training_rows"] == STEPS
    assert result["arm_id"] == arm_id
    assert result["seed"] == seed
    assert result["grid_updates_completed"] == len(expected_grid_steps)
    recorded_learning_rate = float(np.float32(LEARNING_RATE))
    assert all(
        row["learning_rate"] == recorded_learning_rate for row in training
    )
    assert all(row["energy_std_per_site"] >= 0.0 for row in training)

    numeric_columns = (
        "energy_per_site",
        "energy_std_per_site",
        "energy_imaginary_per_site",
        "loss",
        "mean_log_probability",
        "learning_rate",
        "grid_update_seconds",
        "step_seconds",
    )
    assert np.all(
        np.isfinite(
            [row[column] for row in training for column in numeric_columns]
        )
    )
    recomputed_primary = float(
        np.mean([row["energy_per_site"] for row in training[-10:]])
    )
    assert np.isclose(result[PRIMARY_METRIC], recomputed_primary)
    assert len([event for event in events if event["event"] == "run_start"]) == 1
    training_events = [
        event for event in events if event["event"] == "training_step"
    ]
    assert len(training_events) == STEPS
    assert [event["step"] for event in training_events] == list(
        range(1, STEPS + 1)
    )
    assert all(event["arm_id"] == arm_id for event in training_events)
    assert all(event["seed"] == seed for event in training_events)
    assert len([event for event in events if event["event"] == "run_done"]) == 1
    checkpoint = PROJECT / result["checkpoint"]
    assert checkpoint.with_suffix(".index").is_file()
    assert len(list(checkpoint.parent.glob("model.data-*-of-*"))) == 1


def collect_runs():
    runs = []
    for arm_id in ARM_IDS:
        for seed in SEEDS:
            run_dir = RESULTS_ROOT / arm_id / f"seed_{seed}"
            events = [
                json.loads(line)
                for line in (run_dir / "run.log").read_text().splitlines()
            ]
            run = {
                "arm_id": arm_id,
                "seed": seed,
                "run_dir": run_dir,
                "protocol": read_json(run_dir / "protocol.json"),
                "result": read_json(run_dir / "result.json"),
                "training": read_training(run_dir / "training.csv"),
                "events": events,
            }
            validate_run(run)
            runs.append(run)
    assert len(
        {
            run["protocol"]["source_dependencies"]["source_manifest_sha256"]
            for run in runs
        }
    ) == 1
    return runs


def mean_sd(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.mean(values)), float(np.std(values, ddof=1))


def exhaustive_bootstrap_mean_interval(differences):
    differences = np.asarray(differences, dtype=np.float64)
    means = np.asarray(
        [
            np.mean(differences[list(indices)])
            for indices in itertools.product(
                range(len(differences)),
                repeat=len(differences),
            )
        ]
    )
    lower, upper = np.quantile(means, (0.025, 0.975))
    return float(lower), float(upper), len(means)


def exact_sign_flip_pvalue(differences):
    differences = np.asarray(differences, dtype=np.float64)
    observed = abs(float(np.mean(differences)))
    permuted = [
        abs(float(np.mean(differences * signs)))
        for signs in itertools.product((-1.0, 1.0), repeat=len(differences))
    ]
    return float(np.mean(np.asarray(permuted) >= observed))


def holm_adjust(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def build_tables(runs):
    seed_rows = []
    combined_rows = []
    for run in runs:
        arm_id = run["arm_id"]
        seed = run["seed"]
        result = run["result"]
        seed_rows.append(
            {
                "arm_id": arm_id,
                "arm_label": ARM_LABELS[arm_id],
                "seed": seed,
                "parameter_count": result["parameter_count"],
                "effective_parameter_count": result[
                    "effective_parameter_count"
                ],
                "first_energy_per_site": result["first_energy_per_site"],
                "final_energy_per_site": result["final_energy_per_site"],
                "best_energy_per_site": result["best_energy_per_site"],
                PRIMARY_METRIC: result[PRIMARY_METRIC],
                "training_seconds": result["training_seconds"],
                "post_trace_mean_step_seconds": result[
                    "post_trace_mean_step_seconds"
                ],
                "grid_update_seconds": result["grid_update_seconds"],
            }
        )
        for row in run["training"]:
            combined_rows.append(
                {
                    "arm_id": arm_id,
                    "arm_label": ARM_LABELS[arm_id],
                    "seed": seed,
                    **row,
                }
            )

    metrics = (
        "first_energy_per_site",
        "final_energy_per_site",
        "best_energy_per_site",
        PRIMARY_METRIC,
        "training_seconds",
        "post_trace_mean_step_seconds",
        "grid_update_seconds",
    )
    arm_rows = []
    for arm_id in ARM_IDS:
        arm_seed_rows = [row for row in seed_rows if row["arm_id"] == arm_id]
        parameter_counts = {row["parameter_count"] for row in arm_seed_rows}
        effective_parameter_counts = {
            row["effective_parameter_count"] for row in arm_seed_rows
        }
        assert len(parameter_counts) == 1
        assert len(effective_parameter_counts) == 1
        summary = {
            "arm_id": arm_id,
            "arm_label": ARM_LABELS[arm_id],
            "n_seeds": len(arm_seed_rows),
            "parameter_count": parameter_counts.pop(),
            "effective_parameter_count": effective_parameter_counts.pop(),
        }
        for metric in metrics:
            mean, sd = mean_sd([row[metric] for row in arm_seed_rows])
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_sd"] = sd
        arm_rows.append(summary)

    step_rows = []
    for arm_id in ARM_IDS:
        for step in range(1, STEPS + 1):
            values = [
                row["energy_per_site"]
                for row in combined_rows
                if row["arm_id"] == arm_id and row["step"] == step
            ]
            mean, sd = mean_sd(values)
            step_rows.append(
                {
                    "arm_id": arm_id,
                    "arm_label": ARM_LABELS[arm_id],
                    "step": step,
                    "n_seeds": len(values),
                    "energy_per_site_mean": mean,
                    "energy_per_site_sd": sd,
                }
            )

    baseline = {
        row["seed"]: row
        for row in seed_rows
        if row["arm_id"] == "baseline_option05"
    }
    contrast_rows = []
    for arm_id in ARM_IDS[1:]:
        variant = {
            row["seed"]: row
            for row in seed_rows
            if row["arm_id"] == arm_id
        }
        differences = np.asarray(
            [
                variant[seed][PRIMARY_METRIC]
                - baseline[seed][PRIMARY_METRIC]
                for seed in SEEDS
            ],
            dtype=np.float64,
        )
        lower, upper, bootstrap_count = exhaustive_bootstrap_mean_interval(
            differences
        )
        difference_sd = float(np.std(differences, ddof=1))
        wins = int(np.sum(differences < 0.0))
        losses = int(np.sum(differences > 0.0))
        nonzero_pairs = wins + losses
        contrast_rows.append(
            {
                "contrast": f"{arm_id}_minus_baseline_option05",
                "variant_arm_id": arm_id,
                "n_pairs": len(SEEDS),
                "seed_101_difference": float(differences[0]),
                "seed_102_difference": float(differences[1]),
                "seed_103_difference": float(differences[2]),
                "paired_mean_difference": float(np.mean(differences)),
                "paired_difference_sd": difference_sd,
                "paired_median_difference": float(np.median(differences)),
                "paired_cohen_dz": float(np.mean(differences)) / difference_sd,
                "matched_pairs_sign_effect": (wins - losses) / nonzero_pairs,
                "nonzero_pairs": nonzero_pairs,
                "lower_energy_wins": wins,
                "higher_energy_losses": losses,
                "ties": int(np.sum(differences == 0.0)),
                "exhaustive_bootstrap_95_percentile_lower": lower,
                "exhaustive_bootstrap_95_percentile_upper": upper,
                "exhaustive_bootstrap_resamples": bootstrap_count,
                "exact_two_sided_sign_flip_p": exact_sign_flip_pvalue(
                    differences
                ),
            }
        )
    adjusted = holm_adjust(
        [row["exact_two_sided_sign_flip_p"] for row in contrast_rows]
    )
    for row, corrected in zip(contrast_rows, adjusted):
        row["holm_adjusted_p"] = corrected
    return seed_rows, arm_rows, step_rows, contrast_rows, combined_rows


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
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for arm_id in ARM_IDS:
        color = COLORS[arm_id]
        linestyle = LINESTYLES[arm_id]
        for seed in SEEDS:
            rows = [
                row
                for row in combined_rows
                if row["arm_id"] == arm_id and row["seed"] == seed
            ]
            ax.plot(
                [row["step"] for row in rows],
                [row["energy_per_site"] for row in rows],
                color=color,
                linestyle=linestyle,
                linewidth=0.7,
                alpha=0.28,
            )
        rows = [row for row in step_rows if row["arm_id"] == arm_id]
        steps = np.asarray([row["step"] for row in rows])
        means = np.asarray([row["energy_per_site_mean"] for row in rows])
        sds = np.asarray([row["energy_per_site_sd"] for row in rows])
        ax.fill_between(
            steps,
            means - sds,
            means + sds,
            color=color,
            alpha=0.13,
            linewidth=0.0,
        )
        ax.plot(
            steps,
            means,
            color=color,
            linestyle=linestyle,
            linewidth=1.8,
            label=ARM_LABELS[arm_id],
        )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Energy per site")
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_figure(fig, "figure-01-energy-per-site-vs-step")


def plot_endpoints_and_runtime(seed_rows):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))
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
        axes[0].plot(
            positions,
            values,
            color="#7F7F7F",
            linewidth=0.8,
            alpha=0.65,
            marker="o",
            markersize=3.5,
        )
    for index, arm_id in enumerate(ARM_IDS):
        values = [
            row[PRIMARY_METRIC]
            for row in seed_rows
            if row["arm_id"] == arm_id
        ]
        mean, sd = mean_sd(values)
        axes[0].errorbar(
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

    for seed in SEEDS:
        values = [
            next(
                row["training_seconds"]
                for row in seed_rows
                if row["arm_id"] == arm_id and row["seed"] == seed
            )
            for arm_id in ARM_IDS
        ]
        axes[1].plot(
            positions,
            values,
            color="#7F7F7F",
            linewidth=0.8,
            alpha=0.65,
            marker="o",
            markersize=3.5,
        )
    for index, arm_id in enumerate(ARM_IDS):
        values = [
            row["training_seconds"]
            for row in seed_rows
            if row["arm_id"] == arm_id
        ]
        mean, sd = mean_sd(values)
        axes[1].errorbar(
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

    short_labels = ("Option 5", "Drop-in", "Full Z2")
    for axis in axes:
        axis.set_xticks(positions, short_labels)
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)
    axes[0].set_ylabel("Trailing-10 mean energy per site")
    axes[1].set_ylabel("Training time (s)")
    axes[0].text(-0.12, 1.03, "a", transform=axes[0].transAxes, fontweight="bold")
    axes[1].text(-0.12, 1.03, "b", transform=axes[1].transAxes, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "figure-02-endpoint-and-runtime")


def markdown_arm_table(arm_rows):
    lines = [
        "| Arm | Raw trainable parameters | Effective parameters | Trailing-10 energy/site, mean +/- SD | Final energy/site, mean +/- SD | Training time (s), mean +/- SD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in arm_rows:
        lines.append(
            f"| {row['arm_label']} | {row['parameter_count']} | "
            f"{row['effective_parameter_count']} | "
            f"{row[PRIMARY_METRIC + '_mean']:.10f} +/- "
            f"{row[PRIMARY_METRIC + '_sd']:.10f} | "
            f"{row['final_energy_per_site_mean']:.10f} +/- "
            f"{row['final_energy_per_site_sd']:.10f} | "
            f"{row['training_seconds_mean']:.3f} +/- "
            f"{row['training_seconds_sd']:.3f} |"
        )
    return "\n".join(lines)


def markdown_contrast_table(contrast_rows):
    lines = [
        "| Contrast | Paired mean delta | SD of paired delta | Cohen dz | Sign effect | Exhaustive bootstrap 95% interval | Wins / 3 | Exact sign-flip p | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in contrast_rows:
        lines.append(
            f"| {row['variant_arm_id']} - baseline | "
            f"{row['paired_mean_difference']:.10f} | "
            f"{row['paired_difference_sd']:.10f} | "
            f"{row['paired_cohen_dz']:.6f} | "
            f"{row['matched_pairs_sign_effect']:.6f} | "
            f"[{row['exhaustive_bootstrap_95_percentile_lower']:.10f}, "
            f"{row['exhaustive_bootstrap_95_percentile_upper']:.10f}] | "
            f"{row['lower_energy_wins']} | "
            f"{row['exact_two_sided_sign_flip_p']:.6f} | "
            f"{row['holm_adjusted_p']:.6f} |"
        )
    return "\n".join(lines)


def write_reports(arm_rows, contrast_rows):
    best_arm = min(
        arm_rows,
        key=lambda row: row[PRIMARY_METRIC + "_mean"],
    )
    fastest_arm = min(
        arm_rows,
        key=lambda row: row["training_seconds_mean"],
    )
    arm_table = markdown_arm_table(arm_rows)
    contrast_table = markdown_contrast_table(contrast_rows)
    capacity_summary = "; ".join(
        f"{row['arm_label']}: {row['parameter_count']} raw, "
        f"{row['effective_parameter_count']} effective"
        for row in arm_rows
    )

    claims = []
    for row in contrast_rows:
        direction = "lower" if row["paired_mean_difference"] < 0.0 else "higher"
        claims.append(
            "\n".join(
                [
                    f"- Claim: `{row['variant_arm_id']}` had a {direction} observed seed-mean primary endpoint than option 5.",
                    "  - Source evidence: `seed-summary.csv` and `paired-contrasts.csv`.",
                    f"  - Allowed wording: Across seeds 101-103, the paired mean difference was {row['paired_mean_difference']:.10f} energy/site (new minus baseline).",
                    "  - Forbidden stronger wording: The EKAN arm is superior, statistically significant, robust across seeds, or generally better.",
                    "  - Uncertainty: Only three paired seeds were run; the interval and standardized inference are unstable.",
                    "  - Next check: Run a larger predeclared paired-seed study before making a winner claim.",
                    "  - Decision: weaken",
                ]
            )
        )

    analysis_report = f"""# Analysis report

## Analysis question

Does replacing the five option-5 SineKAN branches with Z2-equivariant EKAN branches change variational training performance under the locked L=10, H=128, 100-sample, 200-step protocol? The primary endpoint is the mean energy per site over steps 191-200. Lower is better. The independent paired unit is the random seed.

## Evidence inventory and validation

All 9 predeclared fresh runs are present: 3 arms x 3 seeds (101, 102, 103). Every run contains 200 ordered training rows, a parseable JSON-lines log, protocol JSON, result JSON, and a TensorFlow checkpoint. Every energy and runtime field is finite. Each training step records one 100-sample draw and one all-sample/all-200-bond local-energy evaluation over 20,000 connected rows. All arms use fixed grids and record no adaptive updates ({list(GRID_UPDATE_STEPS)}). The separate core tests reproduce the pinned author's update and validate the pair-tied Z2-safe correction. A quarantined full-size diagnostic showed that repeated projected pseudoinverse refits destabilize this recurrent NQS after the second update, so adaptive refitting is excluded from the performance comparison rather than hidden behind a retry or numerical fallback.

## Primary descriptive result

{arm_table}

The lowest observed three-seed mean primary endpoint was {best_arm['arm_label']} at {best_arm[PRIMARY_METRIC + '_mean']:.10f} energy/site. This is a descriptive ranking, not evidence of population-level superiority.

## Paired comparisons against option 5

Negative deltas favor the EKAN arm.

{contrast_table}

With only three pairs, the exact two-sided sign-flip test has very coarse resolution; even three same-direction differences cannot yield p < 0.05. The bootstrap intervals enumerate all 27 size-three resamples and are descriptive sensitivity summaries, not stable coverage guarantees.

## Runtime observation

The lowest observed mean training time was {fastest_arm['arm_label']} at {fastest_arm['training_seconds_mean']:.3f} +/- {fastest_arm['training_seconds_sd']:.3f} seconds (mean +/- SD, n=3). Runtime includes TensorFlow tracing in the first step; no arm performs an adaptive grid update.

## Interpretation boundary

The matched code path and artifact checks reduce workflow-confounding risk. They do not establish that every remaining difference is caused solely by sublayer suitability. Capacity is not matched ({capacity_summary}); the full equivariant projection especially has fewer effective degrees of freedom. The architectures also have different initialization distributions and runtime kernels. Training-step observations are autocorrelated and are not counted as independent evidence.

## Claim Candidates

{chr(10).join(claims)}
"""

    stats_appendix = f"""# Statistics appendix

## Predeclared comparison

- Primary metric: trailing-10 mean energy per site, lower is better.
- Paired unit: seed, n=3 pairs per contrast.
- Contrasts: drop-in Z2 EKAN minus option 5; full Z2 EKAN minus option 5.
- Multiplicity family: two primary contrasts, Holm adjustment applied.
- Effect sizes: paired mean difference in energy/site, paired Cohen dz, and matched-pairs sign effect `(lower-energy wins - higher-energy losses) / nonzero pairs`.

## Descriptive statistics

{arm_table}

## Paired statistics

{contrast_table}

The exact test enumerates all 2^3 sign assignments of each paired-difference vector and reports the two-sided fraction whose absolute mean is at least the observed absolute mean. The interval enumerates all 3^3 ordinary size-three bootstrap resamples and takes the 2.5th and 97.5th percentiles.

Paired Cohen dz divides the paired mean difference by the sample SD of the three differences. It is included to make the standardized effect explicit, but is highly unstable at n=3. The sign effect ranges from +1 (all pairs favor the new arm because its energy is lower) to -1 (all pairs favor the baseline); it discards difference magnitude.

## Assumptions and limits

- Seed labels are paired across arms because every arm uses the same seeds and protocol.
- No normality-based test is used; three differences cannot diagnose a sampling distribution reliably.
- The 200 training steps are repeated observations within a run and are not treated as 200 replicates.
- The exact test has a minimum attainable two-sided p-value of 0.25 for three nonzero pairs.
- Paired Cohen dz is dominated by the SD estimate from only three differences and must not be generalized.
- Holm-adjusted p-values address only the two declared baseline contrasts.
- The exhaustive bootstrap interval is highly discrete and should not be treated as precise uncertainty quantification.
- Best energy and final energy are secondary descriptive metrics; no additional hypothesis tests are attached to them.
- Runtime is wall-clock evidence from these executions, not a hardware-independent complexity result.
- Capacity is a design consequence and a comparison confound: raw trainable tensors include projected redundant coordinates, while effective parameter counts report the equivariant subspace dimension.

## Numerical and artifact QA

- Expected run count: 9; observed run count: 9.
- Expected rows per run: 200; observed rows per run: 200.
- Samples per step: 100.
- Periodic nearest-neighbor bonds per sample: 200.
- Connected configurations evaluated together per step: 20,000.
- Optimizer: Adam, learning rate 0.0005.
- Gradient rule: elementwise clipping to [-10, 10].
- J1=1 and J2=0.
"""

    figure_catalog = f"""# Figure catalog

## Figure 1

- Filenames: `figures/figure-01-energy-per-site-vs-step.pdf`, `.svg`, `.png`.
- Purpose: Compare the complete energy trajectories while retaining seed-level variation.
- Data source: `combined-training.csv` and `step-summary.csv`.
- Caption draft: Energy per site versus training step for option 5, drop-in Z2 EKAN, and full Z2 EKAN. Thin lines are all three raw seed trajectories; thick lines are seed means and ribbons are +/- 1 SD across seeds (n=3). No smoothing is applied.
- Key observation: The observed endpoint ordering places {best_arm['arm_label']} lowest by the predeclared trailing-10 seed mean.
- Interpretation: The plot shows optimization dynamics and between-seed spread under the matched protocol; it does not supply independent evidence at each step.
- Implication: Use the trajectory to diagnose convergence behavior, then base comparison wording only on paired seed endpoints.
- Known caveat: Ribbons based on three seeds are descriptive and unstable.

## Figure 2

- Filenames: `figures/figure-02-endpoint-and-runtime.pdf`, `.svg`, `.png`.
- Purpose: Show paired primary endpoints and the computational cost observed in the same runs.
- Data source: `seed-summary.csv`.
- Caption draft: Paired seed-level comparison for (a) trailing-10 mean energy per site and (b) total training time. Gray lines connect the same seed across arms; colored squares and error bars show mean +/- 1 SD (n=3). Lower values are favorable in both panels.
- Key observation: The lowest endpoint mean is {best_arm['arm_label']}; the lowest runtime mean is {fastest_arm['arm_label']}.
- Interpretation: Pairing exposes whether the arm difference is directionally consistent across the three common seeds while keeping runtime overhead visible.
- Implication: Any accuracy-cost tradeoff should remain provisional until more paired seeds are run.
- Known caveat: n=3 is insufficient for a stable performance or runtime ranking.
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
        "arm_summary": arm_rows,
        "paired_contrasts": contrast_rows,
        "inference_limit": (
            "n=3 paired seeds; exact tests are coarse and bootstrap intervals "
            "are descriptive"
        ),
    }
    with (OUTPUT / "numeric-summary.json").open("x") as handle:
        json.dump(numeric_summary, handle, indent=2, sort_keys=True)

    plot_energy_curves(combined_rows, step_rows)
    plot_endpoints_and_runtime(seed_rows)
    write_reports(arm_rows, contrast_rows)
    print(json.dumps(numeric_summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
