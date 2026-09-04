"""Validate matched runs and render energy and timing figures."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from protocol import (
    ARM_IDS,
    EXPECTED_PARAMETER_COUNTS,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
)


LABELS = {
    "wide_bspline": "Wide B-spline TKAN-NQS",
    "wide_sinekan": "Wide SineKAN TKAN-NQS",
}
SHORT_LABELS = {
    "wide_bspline": "B-spline",
    "wide_sinekan": "SineKAN",
}
COLORS = {
    "wide_bspline": "#0072B2",
    "wide_sinekan": "#D55E00",
}
TRAINING_FIELDS = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "learning_rate",
    "step_seconds",
)


def configure_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 8,
            "axes.labelsize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def read_rows(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames) != TRAINING_FIELDS:
            raise RuntimeError(f"unexpected training columns in {path}")
        rows = []
        for raw in reader:
            row = {field: float(raw[field]) for field in TRAINING_FIELDS}
            row["step"] = int(row["step"])
            rows.append(row)
    return rows


def load_run(run_root, arm_id):
    run_dir = run_root / arm_id
    protocol = json.loads((run_dir / "protocol.json").read_text())
    result = json.loads((run_dir / "result.json").read_text())
    rows = read_rows(run_dir / "training.csv")
    if len(rows) != STEPS:
        raise RuntimeError(f"expected {STEPS} rows for {arm_id}, found {len(rows)}")
    if [row["step"] for row in rows] != list(range(1, STEPS + 1)):
        raise RuntimeError(f"incomplete step sequence for {arm_id}")
    values = np.asarray(
        [[row[field] for field in TRAINING_FIELDS[1:]] for row in rows],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"non-finite training value for {arm_id}")
    seconds = values[:, -1]
    if np.any(seconds <= 0):
        raise RuntimeError(f"non-positive step time for {arm_id}")
    if protocol["arm_id"] != arm_id:
        raise RuntimeError(f"protocol arm mismatch for {arm_id}")
    if protocol["steps"] != STEPS or protocol["samples_per_step"] != TRAIN_SAMPLES:
        raise RuntimeError(f"protocol training mismatch for {arm_id}")
    if not math.isclose(protocol["learning_rate"], LEARNING_RATE):
        raise RuntimeError(f"protocol learning-rate mismatch for {arm_id}")
    if protocol["seed"] != SEED or protocol["apply_marshall_sign"]:
        raise RuntimeError(f"protocol seed or Marshall-sign mismatch for {arm_id}")
    if protocol["parameter_count"] != EXPECTED_PARAMETER_COUNTS[arm_id]:
        raise RuntimeError(f"parameter-count mismatch for {arm_id}")
    if result["training_rows"] != STEPS:
        raise RuntimeError(f"result row count mismatch for {arm_id}")
    if not math.isclose(
        sum(row["step_seconds"] for row in rows),
        result["training_seconds"],
        abs_tol=1e-6,
    ):
        raise RuntimeError(f"timing sum mismatch for {arm_id}")
    if not (run_dir / "checkpoint/model.index").is_file():
        raise RuntimeError(f"missing checkpoint for {arm_id}")
    return {"dir": run_dir, "protocol": protocol, "result": result, "rows": rows}


def rolling(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def individual_energy_figure(arm_id, run, figures):
    rows = run["rows"]
    steps = np.asarray([row["step"] for row in rows])
    energies = np.asarray([row["energy_per_site"] for row in rows])
    energy_std = np.asarray([row["energy_std_per_site"] for row in rows])
    sem = energy_std / math.sqrt(TRAIN_SAMPLES)
    color = COLORS[arm_id]
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.fill_between(
        steps,
        energies - sem,
        energies + sem,
        color=color,
        alpha=0.16,
        linewidth=0,
        label="Within-step MC SEM",
    )
    ax.plot(steps, energies, color=color, alpha=0.42, linewidth=0.75, label="Per-step energy")
    ax.plot(
        steps[9:],
        rolling(energies),
        color=color,
        linewidth=1.8,
        label="10-step moving mean",
    )
    ax.scatter([steps[-1]], [energies[-1]], color="black", s=18, zorder=5)
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel("Energy per site, E/N")
    ax.set_xlim(1, STEPS)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / f"figure-{1 if arm_id == 'wide_bspline' else 2:02d}-{arm_id}-energy-per-site-vs-step")


def comparison_figure(runs, summaries, figures):
    fig, (energy_ax, time_ax) = plt.subplots(
        1,
        2,
        figsize=(7.2047, 3.25),
        gridspec_kw={"width_ratios": (2.4, 1.0)},
        constrained_layout=True,
    )
    for arm_id in ARM_IDS:
        rows = runs[arm_id]["rows"]
        steps = np.asarray([row["step"] for row in rows])
        energies = np.asarray([row["energy_per_site"] for row in rows])
        energy_ax.plot(steps, energies, color=COLORS[arm_id], alpha=0.20, linewidth=0.65)
        energy_ax.plot(
            steps[9:],
            rolling(energies),
            color=COLORS[arm_id],
            linewidth=1.8,
            label=SHORT_LABELS[arm_id],
        )
    energy_ax.set_xlabel("Training step")
    energy_ax.set_ylabel("Energy per site, E/N")
    energy_ax.set_xlim(1, STEPS)
    energy_ax.grid(axis="y", alpha=0.28)
    energy_ax.legend(loc="best")
    energy_ax.text(0.01, 0.98, "a", transform=energy_ax.transAxes, va="top", fontweight="bold")

    seconds = [summaries[arm_id]["training_seconds"] for arm_id in ARM_IDS]
    bars = time_ax.bar(
        np.arange(len(ARM_IDS)),
        seconds,
        color=[COLORS[arm_id] for arm_id in ARM_IDS],
        width=0.62,
    )
    time_ax.set_xticks(np.arange(len(ARM_IDS)), [SHORT_LABELS[arm_id] for arm_id in ARM_IDS])
    time_ax.set_ylabel("Recorded training time (s)")
    time_ax.grid(axis="y", alpha=0.28)
    for bar, value in zip(bars, seconds):
        time_ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    time_ax.text(0.01, 0.98, "b", transform=time_ax.transAxes, va="top", fontweight="bold")
    save_figure(fig, figures / "figure-03-matched-energy-and-training-time")


def timing_figure(runs, figures):
    fig, ax = plt.subplots(figsize=(7.0, 3.6), constrained_layout=True)
    for arm_id in ARM_IDS:
        rows = runs[arm_id]["rows"]
        ax.plot(
            [row["step"] for row in rows],
            [row["step_seconds"] for row in rows],
            color=COLORS[arm_id],
            linewidth=1.0,
            label=SHORT_LABELS[arm_id],
        )
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Step time (seconds, log scale)")
    ax.set_xlim(1, STEPS)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-04-step-time-vs-step")


def summarize(arm_id, run):
    energies = np.asarray([row["energy_per_site"] for row in run["rows"]])
    seconds = np.asarray([row["step_seconds"] for row in run["rows"]])
    return {
        "arm_id": arm_id,
        "label": LABELS[arm_id],
        "parameter_count": EXPECTED_PARAMETER_COUNTS[arm_id],
        "seed": SEED,
        "training_rows": STEPS,
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_10_sd_across_rows": float(np.std(energies[-10:], ddof=0)),
        "training_seconds": float(np.sum(seconds)),
        "training_wall_seconds": float(run["result"]["training_wall_seconds"]),
        "first_step_seconds": float(seconds[0]),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
    }


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    configure_matplotlib()
    runs = {arm_id: load_run(args.run_root, arm_id) for arm_id in ARM_IDS}
    summaries = {arm_id: summarize(arm_id, runs[arm_id]) for arm_id in ARM_IDS}
    output = args.run_root / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    for arm_id in ARM_IDS:
        individual_energy_figure(arm_id, runs[arm_id], figures)
    comparison_figure(runs, summaries, figures)
    timing_figure(runs, figures)

    write_csv(output / "summary.csv", [summaries[arm_id] for arm_id in ARM_IDS])
    combined = []
    for arm_id in ARM_IDS:
        combined.extend({"arm_id": arm_id, **row} for row in runs[arm_id]["rows"])
    write_csv(output / "combined-training.csv", combined)
    comparison = {
        "parameter_count_difference_sine_minus_bspline": (
            EXPECTED_PARAMETER_COUNTS["wide_sinekan"]
            - EXPECTED_PARAMETER_COUNTS["wide_bspline"]
        ),
        "parameter_count_relative_difference": (
            EXPECTED_PARAMETER_COUNTS["wide_sinekan"]
            / EXPECTED_PARAMETER_COUNTS["wide_bspline"]
            - 1.0
        ),
        "final_energy_sine_minus_bspline": (
            summaries["wide_sinekan"]["final_energy_per_site"]
            - summaries["wide_bspline"]["final_energy_per_site"]
        ),
        "last_10_energy_sine_minus_bspline": (
            summaries["wide_sinekan"]["last_10_mean_energy_per_site"]
            - summaries["wide_bspline"]["last_10_mean_energy_per_site"]
        ),
        "training_time_sine_over_bspline": (
            summaries["wide_sinekan"]["training_seconds"]
            / summaries["wide_bspline"]["training_seconds"]
        ),
        "seed_count_per_model": 1,
        "inferential_statistics": False,
    }
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")

    bspline = summaries["wide_bspline"]
    sine = summaries["wide_sinekan"]
    (output / "analysis-report.md").write_text(
        f"""# Matched B-spline and SineKAN TKAN-NQS diagnostic

Both unchanged models were run at L=10, H=128, seed 101 with 100 samples per
update, 500 Adam updates, a constant learning rate of 5e-4, periodic boundaries,
and no Marshall or other imposed symmetry constraint.

| Model | Parameters | Final E/site | Best E/site | Last-10 mean | Training time (s) |
|---|---:|---:|---:|---:|---:|
| Wide B-spline | {bspline['parameter_count']:,} | {bspline['final_energy_per_site']:.10f} | {bspline['best_energy_per_site']:.10f} | {bspline['last_10_mean_energy_per_site']:.10f} | {bspline['training_seconds']:.3f} |
| Wide SineKAN | {sine['parameter_count']:,} | {sine['final_energy_per_site']:.10f} | {sine['best_energy_per_site']:.10f} | {sine['last_10_mean_energy_per_site']:.10f} | {sine['training_seconds']:.3f} |

This is a one-seed finite-budget diagnostic. Sequential training rows are
correlated, and no independent post-checkpoint evaluation or significance test
was performed.
"""
    )
    (output / "FIGURE_CONTRACT.md").write_text(
        """# Figure contract

- Core conclusion: show the full matched energy trajectories and recorded training costs without claiming seed-level superiority.
- Archetype: quantitative grid with energy as the hero evidence and timing as supporting evidence.
- Backend: Python/matplotlib only.
- Source data: all 500 rows per model from the flushed training CSV files.
- Statistics: within-step Monte Carlo SEM on individual curves; no across-seed interval or hypothesis test.
- Export: editable SVG/PDF and 600 dpi PNG/TIFF at approximately double-column width.
"""
    )
    (output / "FIGURE_QA.md").write_text(
        """# Figure QA

- Reuse level: structural adaptation of the prior energy/timing plot family.
- Mapping: `step` to x; `energy_per_site` to y; `energy_std_per_site/sqrt(100)` to within-step SEM; `step_seconds` to timing.
- Inclusion: 500 of 500 rows for each model; no filtering or downsampling.
- Transformations: ten-step moving arithmetic mean for display; positive-guarded log axis for per-step time.
- Interpretation: one seed per model; rows are correlated optimizer states; no inferential comparison.
- Outputs: SVG, PDF, 600 dpi PNG, and 600 dpi compressed TIFF.
"""
    )
    print(json.dumps({"summaries": summaries, "comparison": comparison}, indent=2))


if __name__ == "__main__":
    main()
