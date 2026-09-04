"""Validate a completed control run and render energy and timing figures."""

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
    ARM_ID,
    EXPECTED_EFFECTIVE_PARAMETER_COUNT,
    EXPECTED_RAW_PARAMETER_COUNT,
    LEARNING_RATE,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
)


FIELDS = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "learning_rate",
    "step_seconds",
)
COLOR = "#0072B2"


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
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def read_rows(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames) != FIELDS:
            raise RuntimeError("unexpected training columns")
        rows = []
        for raw in reader:
            row = {field: float(raw[field]) for field in FIELDS}
            row["step"] = int(row["step"])
            rows.append(row)
    return rows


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


def duration(seconds):
    minutes, secs = divmod(seconds, 60.0)
    return f"{int(minutes)} min {secs:.1f} s"


def main():
    args = parse_args()
    configure_matplotlib()
    protocol = json.loads((args.run_dir / "protocol.json").read_text())
    result = json.loads((args.run_dir / "result.json").read_text())
    rows = read_rows(args.run_dir / "training.csv")
    if len(rows) != STEPS:
        raise RuntimeError(f"expected {STEPS} rows, found {len(rows)}")
    if [row["step"] for row in rows] != list(range(1, STEPS + 1)):
        raise RuntimeError("training steps are not the complete 1..500 sequence")
    values = np.asarray([[row[field] for field in FIELDS[1:]] for row in rows])
    if not np.all(np.isfinite(values)):
        raise RuntimeError("non-finite training value found")
    step_seconds = values[:, -1]
    if np.any(step_seconds <= 0):
        raise RuntimeError("non-positive step time found")
    if protocol["arm_id"] != ARM_ID:
        raise RuntimeError("wrong experiment arm")
    if protocol["internal_global_spin_flip_z2"]:
        raise RuntimeError("analysis input unexpectedly enables internal Z2")
    if protocol["apply_marshall_sign"]:
        raise RuntimeError("analysis input unexpectedly enables Marshall phase")
    if protocol["steps"] != STEPS or protocol["samples_per_step"] != TRAIN_SAMPLES:
        raise RuntimeError("wrong training protocol")
    if protocol["seed"] != SEED or not math.isclose(
        protocol["learning_rate"], LEARNING_RATE
    ):
        raise RuntimeError("wrong seed or learning rate")
    if protocol["raw_parameter_count"] != EXPECTED_RAW_PARAMETER_COUNT:
        raise RuntimeError("raw parameter-count mismatch")
    if protocol["effective_parameter_count"] != EXPECTED_EFFECTIVE_PARAMETER_COUNT:
        raise RuntimeError("effective parameter-count mismatch")
    if result["training_rows"] != STEPS:
        raise RuntimeError("result row-count mismatch")
    if not math.isclose(
        sum(row["step_seconds"] for row in rows),
        result["training_seconds"],
        abs_tol=1e-6,
    ):
        raise RuntimeError("timing sum mismatch")
    if not (args.run_dir / "checkpoint/model.index").is_file():
        raise RuntimeError("missing checkpoint")

    steps = np.asarray([row["step"] for row in rows])
    energies = np.asarray([row["energy_per_site"] for row in rows])
    energy_std = np.asarray([row["energy_std_per_site"] for row in rows])
    sem = energy_std / math.sqrt(TRAIN_SAMPLES)
    rolling = np.convolve(energies, np.ones(10) / 10.0, mode="valid")
    output = args.run_dir / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.fill_between(
        steps,
        energies - sem,
        energies + sem,
        color=COLOR,
        alpha=0.16,
        linewidth=0,
        label="Within-step MC SEM",
    )
    ax.plot(
        steps,
        energies,
        color=COLOR,
        alpha=0.42,
        linewidth=0.75,
        label="Per-step energy",
    )
    ax.plot(
        steps[9:],
        rolling,
        color=COLOR,
        linewidth=1.8,
        label="10-step moving mean",
    )
    ax.scatter([steps[-1]], [energies[-1]], color="black", s=18, zorder=5)
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel("Energy per site, E/N")
    ax.set_xlim(1, STEPS)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(
        fig,
        figures / "figure-01-unconstrained-layernorm-ekan-energy-vs-step",
    )

    fig, ax = plt.subplots(figsize=(7.0, 3.6), constrained_layout=True)
    ax.plot(steps, step_seconds, color=COLOR, linewidth=1.0)
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Step time (seconds, log scale)")
    ax.set_xlim(1, STEPS)
    ax.grid(True, which="both", alpha=0.25)
    save_figure(
        fig,
        figures / "figure-02-unconstrained-layernorm-ekan-step-time",
    )

    summary = {
        "arm_id": ARM_ID,
        "seed": SEED,
        "training_rows": STEPS,
        "raw_parameter_count": EXPECTED_RAW_PARAMETER_COUNT,
        "effective_parameter_count": EXPECTED_EFFECTIVE_PARAMETER_COUNT,
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_10_sd_across_rows": float(np.std(energies[-10:], ddof=0)),
        "training_seconds": float(np.sum(step_seconds)),
        "training_duration": duration(float(np.sum(step_seconds))),
        "training_wall_seconds": float(result["training_wall_seconds"]),
        "first_step_seconds": float(step_seconds[0]),
        "post_trace_median_step_seconds": float(np.median(step_seconds[1:])),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    (output / "analysis-report.md").write_text(
        f"""# Unconstrained LayerNorm EKAN diagnostic

The exact Z2-off five-branch LayerNorm EKAN control was run at L=10, H=128,
seed 101 with 100 samples per optimizer call, 500 Adam calls, constant learning
rate 5e-4, periodic boundaries, full-batch local energy, and no Marshall phase
or other symmetry processing.

| Metric | Value |
|---|---:|
| Final E/site | {summary['final_energy_per_site']:.10f} |
| Best E/site | {summary['best_energy_per_site']:.10f} (step {summary['best_energy_step']}) |
| Last-10 mean E/site | {summary['last_10_mean_energy_per_site']:.10f} |
| Recorded training time | {summary['training_seconds']:.3f} s |
| Raw / effective parameters | {EXPECTED_RAW_PARAMETER_COUNT:,} / {EXPECTED_EFFECTIVE_PARAMETER_COUNT:,} |

This is a one-seed finite-budget diagnostic. Sequential rows are correlated,
and no independent post-checkpoint evaluation was performed.
"""
    )
    (output / "FIGURE_CONTRACT.md").write_text(
        """# Figure contract

- Core conclusion: show all 500 energy rows and recorded training cost without claiming general performance.
- Source data: all flushed training rows, with no filtering or downsampling.
- Statistics: within-step Monte Carlo SEM only; no seed-level interval or hypothesis test.
- Export: editable SVG/PDF and 600 dpi PNG/TIFF.
"""
    )
    (output / "FIGURE_QA.md").write_text(
        """# Figure QA

- Mapping: step to x; energy_per_site to y; energy_std_per_site/sqrt(100) to within-step SEM.
- Inclusion: 500 of 500 rows; no filtering or downsampling.
- Transformations: ten-step moving arithmetic mean for display and log scale for positive step times.
- Interpretation: one seed and correlated optimizer states; no inferential comparison.
"""
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
