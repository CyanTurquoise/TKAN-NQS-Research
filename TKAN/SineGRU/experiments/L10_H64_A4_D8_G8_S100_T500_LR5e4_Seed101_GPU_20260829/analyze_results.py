"""Validate the completed run and create energy and timing artifacts."""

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
    "mean_log_probability",
    "gradient_global_norm",
    "learning_rate",
    "step_seconds",
    "cumulative_training_seconds",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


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


def configure_matplotlib():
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


def duration(seconds):
    hours, remainder = divmod(seconds, 3600.0)
    minutes, seconds = divmod(remainder, 60.0)
    if hours >= 1.0:
        return f"{int(hours)} h {int(minutes)} min {seconds:.1f} s"
    return f"{int(minutes)} min {seconds:.1f} s"


def main():
    args = parse_args()
    protocol = json.loads((args.run_dir / "protocol.json").read_text())
    result = json.loads((args.run_dir / "result.json").read_text())
    rows = read_rows(args.run_dir / "training.csv")
    expected_steps = int(protocol["steps"])
    if len(rows) != expected_steps:
        raise RuntimeError(f"expected {expected_steps} rows, found {len(rows)}")
    steps = np.asarray([row["step"] for row in rows], np.int64)
    if not np.array_equal(steps, np.arange(1, expected_steps + 1)):
        raise RuntimeError("training rows are not the complete step sequence")
    values = np.asarray([[row[field] for field in FIELDS[1:]] for row in rows])
    if not np.all(np.isfinite(values)):
        raise RuntimeError("non-finite training result")
    energies = values[:, 0]
    energy_std = values[:, 1]
    step_seconds = values[:, 7]
    if not math.isclose(
        float(np.sum(step_seconds)),
        float(result["training_seconds"]),
        abs_tol=1e-6,
    ):
        raise RuntimeError("training.csv and result.json timing totals differ")
    output = args.run_dir / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True)
    configure_matplotlib()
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
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel("Energy per site, E/N")
    ax.set_xlim(1, expected_steps)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-01-energy-per-site-vs-training-step")

    fig, ax = plt.subplots(figsize=(7.0, 3.6), constrained_layout=True)
    ax.plot(steps, step_seconds, color="#0072B2", linewidth=1.1)
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Step time (seconds, log scale)")
    ax.set_xlim(1, expected_steps)
    ax.grid(True, which="both", alpha=0.25)
    save_figure(fig, figures / "figure-02-step-time-vs-training-step")

    best_index = int(np.argmin(energies))
    summary = {
        "experiment": protocol["experiment"],
        "seed_count": 1,
        "seed": protocol["seed"],
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(energies[best_index]),
        "best_energy_step": int(steps[best_index]),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "last_50_sd_across_steps": float(np.std(energies[-50:], ddof=0)),
        "training_seconds": float(result["training_seconds"]),
        "training_duration": duration(float(result["training_seconds"])),
        "wall_seconds": float(result["wall_seconds"]),
        "first_step_seconds": float(step_seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(step_seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(step_seconds[1:])),
        "post_trace_steps_per_second": float(1.0 / np.mean(step_seconds[1:])),
        "parameter_count": int(result["parameter_count"]),
        "gpu": protocol["gpu_details"]["device_name"],
    }
    (output / "numeric-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    with (output / "numeric-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary.keys())
        writer.writeheader()
        writer.writerow(summary)
    (output / "analysis-report.md").write_text(
        f"""# SineGRU one-seed L10 training diagnostic

This run tests the periodic `PeriodicSineGRUNQS` with H=64, A=4, D=8, G=8,
five SineKAN branches, a learned complex phase, and no Marshall/U(1)/C4v/parity
constraint. It uses {protocol['samples_per_step']} samples for each of
{protocol['steps']} Adam updates at learning rate {protocol['learning_rate']}.

| Metric | Value |
| --- | ---: |
| First sampled energy/site | {summary['first_energy_per_site']:.10f} |
| Final sampled energy/site | {summary['final_energy_per_site']:.10f} |
| Best sampled energy/site | {summary['best_energy_per_site']:.10f} (step {summary['best_energy_step']}) |
| Last-10 mean energy/site | {summary['last_10_mean_energy_per_site']:.10f} |
| Last-50 mean energy/site | {summary['last_50_mean_energy_per_site']:.10f} |
| Last-50 SD across correlated steps | {summary['last_50_sd_across_steps']:.10f} |
| Recorded training time | {summary['training_seconds']:.3f} s ({summary['training_duration']}) |
| First traced step | {summary['first_step_seconds']:.3f} s |
| Median later step | {summary['post_trace_median_step_seconds']:.3f} s |
| Trainable parameters | {summary['parameter_count']:,} |
| GPU | {summary['gpu']} |

## Claim candidates

- Claim: Under this exact one-seed finite-budget protocol, the energy trajectory
  moved from {summary['first_energy_per_site']:.6f} to a last-10 mean of
  {summary['last_10_mean_energy_per_site']:.6f} per site.
  - Source evidence: all {protocol['steps']} rows in `training.csv` and Figure 1.
  - Allowed wording: descriptive result for seed {protocol['seed']} only.
  - Forbidden stronger wording: statistically significant improvement or
    superiority over Moss/Option 5.
  - Uncertainty: no independent seed replication or post-checkpoint evaluation.
  - Next check: repeat matched seeds and evaluate fresh checkpoint samples.
  - Decision: keep as a finite-budget diagnostic.
"""
    )
    (output / "stats-appendix.md").write_text(
        f"""# Statistical appendix

- Independent seeds: 1.
- Sequential training rows: {len(rows)} correlated optimizer states.
- Monte Carlo samples per row: {protocol['samples_per_step']}.
- Figure-1 ribbon: within-step local-energy SEM, not seed uncertainty.
- Moving mean: arithmetic 10-step window for visualization only.
- Rows filtered or downsampled: none.
- Inferential tests and between-seed effect sizes: not valid with one seed.
- Independent post-checkpoint evaluation: not performed.
"""
    )
    (output / "figure-catalog.md").write_text(
        f"""# Figure catalog

## Figure 1: Energy per site versus training step

- Files: `figures/figure-01-energy-per-site-vs-training-step.pdf`, `.svg`, `.png`.
- Purpose: show whether the one-seed VMC trajectory lowers and stabilizes its
  sampled energy during the 500-update budget.
- Data: every row of `training.csv`; no filtering or downsampling.
- Caption requirements: state L=10, 100 samples/update, seed 101, energy-before-
  update semantics, 10-step moving mean, and that the ribbon is within-step SEM.
- Observation: first E/N={summary['first_energy_per_site']:.6f}, final
  E/N={summary['final_energy_per_site']:.6f}, last-10 mean
  E/N={summary['last_10_mean_energy_per_site']:.6f}.
- Interpretation: descriptive optimization behavior for one seed only.
- Decision impact: determines whether matched multi-seed evaluation is worth
  running; it cannot establish an architecture comparison.

## Figure 2: Step time versus training step

- Files: `figures/figure-02-step-time-vs-training-step.pdf`, `.svg`, `.png`.
- Purpose: separate first-step tracing cost from steady-state GPU update time.
- Data: synchronized wall time for every optimizer step in `training.csv`.
- Caption requirements: identify the logarithmic y-axis and RTX 4090 D GPU.
- Observation: first step={summary['first_step_seconds']:.3f} s; median later
  step={summary['post_trace_median_step_seconds']:.3f} s.
- Interpretation: the first step includes TensorFlow graph tracing; later values
  represent the recurring full-batch update cost.
- Decision impact: estimates the compute budget for seed replication.
"""
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
