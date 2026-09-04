"""Validate a completed Moss run and create energy and timing artifacts."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIELDS = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "temperature",
    "learning_rate",
    "step_seconds",
    "cumulative_training_seconds",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def duration(seconds):
    hours, remainder = divmod(seconds, 3600.0)
    minutes, seconds = divmod(remainder, 60.0)
    if hours >= 1:
        return f"{int(hours)} h {int(minutes)} min {seconds:.1f} s"
    return f"{int(minutes)} min {seconds:.1f} s"


def read_rows(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames) != FIELDS:
            raise RuntimeError(f"unexpected columns in {path}")
        rows = []
        for raw in reader:
            row = {field: float(raw[field]) for field in FIELDS}
            row["step"] = int(row["step"])
            rows.append(row)
    return rows


def configure_plotting():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 9,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    protocol = json.loads((args.run_dir / "protocol.json").read_text())
    result = json.loads((args.run_dir / "result.json").read_text())
    rows = read_rows(args.run_dir / "training.csv")
    expected_steps = int(protocol["steps"])
    if len(rows) != expected_steps:
        raise RuntimeError(f"expected {expected_steps} rows, found {len(rows)}")
    steps = np.asarray([row["step"] for row in rows], dtype=np.int64)
    if not np.array_equal(steps, np.arange(1, expected_steps + 1)):
        raise RuntimeError("training rows are not the full ordered step sequence")
    values = np.asarray([[row[field] for field in FIELDS[1:]] for row in rows])
    if not np.all(np.isfinite(values)):
        raise RuntimeError("non-finite training output")
    energies = values[:, 0]
    energy_std = values[:, 1]
    imaginary_energy = values[:, 2]
    step_seconds = values[:, 6]
    if not math.isclose(
        float(np.sum(step_seconds)),
        float(result["recorded_step_seconds"]),
        abs_tol=1e-6,
    ):
        raise RuntimeError("CSV timing and result.json timing disagree")
    output = args.run_dir / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=False)
    configure_plotting()
    rolling_window = 10
    rolling = np.convolve(
        energies,
        np.ones(rolling_window) / rolling_window,
        mode="valid",
    )
    within_step_sem = energy_std / math.sqrt(int(protocol["samples_per_step"]))
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.fill_between(
        steps,
        energies - within_step_sem,
        energies + within_step_sem,
        color="#56B4E9",
        alpha=0.18,
        linewidth=0,
        label="Within-step Monte Carlo SEM",
    )
    ax.plot(
        steps,
        energies,
        color="#56B4E9",
        alpha=0.52,
        linewidth=0.8,
        label="Per-step energy",
    )
    ax.plot(
        steps[rolling_window - 1 :],
        rolling,
        color="#D55E00",
        linewidth=2.0,
        label="10-step moving mean",
    )
    ax.scatter([steps[-1]], [energies[-1]], color="black", s=20, zorder=5)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Energy per site, E/N")
    ax.set_xlim(1, expected_steps)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "energy-per-site-vs-training-step")
    fig, ax = plt.subplots(figsize=(7.0, 3.6), constrained_layout=True)
    ax.plot(steps, step_seconds, color="#0072B2", linewidth=1.1)
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Step time (seconds, log scale)")
    ax.set_xlim(1, expected_steps)
    ax.grid(True, which="both", alpha=0.25)
    save_figure(fig, figures / "step-time-vs-training-step")
    best_index = int(np.argmin(energies))
    gpu_name = protocol["gpu_details"].get("device_name", "unknown GPU")
    summary = {
        "experiment": protocol["experiment"],
        "seed_count": 1,
        "seed": protocol["seed"],
        "parameter_count": result["parameter_count"],
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(energies[best_index]),
        "best_energy_step": int(steps[best_index]),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "last_50_sd_across_steps": float(np.std(energies[-50:], ddof=0)),
        "max_abs_imaginary_energy_per_site": float(np.max(np.abs(imaginary_energy))),
        "recorded_step_seconds": float(result["recorded_step_seconds"]),
        "recorded_step_duration": duration(float(result["recorded_step_seconds"])),
        "train_call_wall_seconds": float(result["train_call_wall_seconds"]),
        "train_call_wall_duration": duration(float(result["train_call_wall_seconds"])),
        "total_wall_seconds": float(result["wall_seconds"]),
        "first_step_seconds": float(step_seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(step_seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(step_seconds[1:])),
        "post_trace_steps_per_second": float(1.0 / np.mean(step_seconds[1:])),
        "gpu": gpu_name,
        "tensorflow_version": protocol["tensorflow_version"],
    }
    (output / "numeric-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "numeric-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary.keys())
        writer.writeheader()
        writer.writerow(summary)
    (output / "report.md").write_text(
        f"""# Original Moss periodic L10 one-seed diagnostic

This is the byte-identical original `Moss/Square` periodic MDPeriodic model,
run with `H=69`, a learned complex phase, and Marshall, U(1), C4v, and spin
parity all disabled. Each of 500 Adam updates used 100 fresh autoregressive
samples at a constant learning rate of 5e-4.

| Metric | Value |
| --- | ---: |
| Trainable parameters | {summary['parameter_count']:,} |
| First sampled energy/site | {summary['first_energy_per_site']:.10f} |
| Final sampled energy/site | {summary['final_energy_per_site']:.10f} |
| Best sampled energy/site | {summary['best_energy_per_site']:.10f} (step {summary['best_energy_step']}) |
| Last-10 mean energy/site | {summary['last_10_mean_energy_per_site']:.10f} |
| Last-50 mean energy/site | {summary['last_50_mean_energy_per_site']:.10f} |
| Last-50 SD across steps | {summary['last_50_sd_across_steps']:.10f} |
| Recorded optimizer-step time | {summary['recorded_step_seconds']:.3f} s ({summary['recorded_step_duration']}) |
| Full `train_` call time | {summary['train_call_wall_seconds']:.3f} s ({summary['train_call_wall_duration']}) |
| First traced step | {summary['first_step_seconds']:.3f} s |
| Median later step | {summary['post_trace_median_step_seconds']:.3f} s |
| GPU | {summary['gpu']} |

This is a finite-budget trajectory for one seed. Sequential training rows are
correlated, the ribbon is within-step Monte Carlo SEM rather than seed
uncertainty, and no independent post-checkpoint evaluation was performed.
"""
    )
    (output / "figure-catalog.md").write_text(
        f"""# Figure catalog

## Energy per site versus training step

- Files: `figures/energy-per-site-vs-training-step.png`, `.pdf`, `.svg`.
- Data: all {expected_steps} rows in `training.csv`, without filtering or downsampling.
- Raw pale line: per-update sampled energy; orange line: 10-step moving mean.
- Ribbon: within-step local-energy SEM from 100 samples, not between-seed uncertainty.
- Final E/N: {summary['final_energy_per_site']:.8f}; last-10 mean E/N: {summary['last_10_mean_energy_per_site']:.8f}.

## Step time versus training step

- Files: `figures/step-time-vs-training-step.png`, `.pdf`, `.svg`.
- First step includes TensorFlow tracing; later steps are recurring CUDA update cost.
- First step: {summary['first_step_seconds']:.3f} s; median later step: {summary['post_trace_median_step_seconds']:.3f} s.
"""
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
