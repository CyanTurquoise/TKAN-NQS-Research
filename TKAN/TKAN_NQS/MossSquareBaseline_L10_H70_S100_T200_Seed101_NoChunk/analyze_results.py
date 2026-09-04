"""Validate a completed Moss former-protocol run and render its figures."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def duration(seconds):
    hours, remainder = divmod(seconds, 3600.0)
    minutes, secs = divmod(remainder, 60.0)
    if hours >= 1.0:
        return f"{int(hours)} h {int(minutes)} min {secs:.1f} s"
    return f"{int(minutes)} min {secs:.1f} s"


def main():
    args = parse_args()
    protocol = json.loads((args.run_dir / "protocol.json").read_text())
    result = json.loads((args.run_dir / "result.json").read_text())
    rows = read_rows(args.run_dir / "training.csv")
    expected_rows = int(protocol["steps"])
    if len(rows) != expected_rows:
        raise RuntimeError(f"expected {expected_rows} rows, found {len(rows)}")
    if protocol["chunking_enabled"] or protocol["chunk_size"] is not None:
        raise RuntimeError("completed run does not satisfy the no-chunk contract")

    steps = np.asarray([int(row["step"]) for row in rows], np.int64)
    if not np.array_equal(steps, np.arange(1, expected_rows + 1)):
        raise RuntimeError("training steps are not the complete 1..steps sequence")
    energies = np.asarray([float(row["energy_per_site"]) for row in rows])
    energy_std = np.asarray([float(row["energy_std_per_site"]) for row in rows])
    step_seconds = np.asarray([float(row["step_seconds"]) for row in rows])
    if not np.all(np.isfinite(np.concatenate((energies, energy_std, step_seconds)))):
        raise RuntimeError("non-finite energy or timing values found")
    if np.any(step_seconds <= 0):
        raise RuntimeError("non-positive step time found; log-scale timing plot is invalid")
    csv_seconds = float(np.sum(step_seconds))
    if not math.isclose(csv_seconds, result["training_seconds"], abs_tol=1e-6):
        raise RuntimeError("CSV step-time sum does not match result.json")

    output = args.run_dir / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rolling_window = 10
    rolling = np.convolve(energies, np.ones(rolling_window) / rolling_window, mode="valid")
    sem = energy_std / math.sqrt(int(protocol["samples_per_step"]))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 9,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.fill_between(
        steps,
        energies - sem,
        energies + sem,
        color="#56B4E9",
        alpha=0.18,
        linewidth=0,
        label="Within-step MC SEM",
    )
    ax.plot(steps, energies, color="#56B4E9", linewidth=0.9, label="Per-step energy")
    ax.plot(
        steps[rolling_window - 1 :],
        rolling,
        color="#D55E00",
        linewidth=2.0,
        label="10-step moving mean",
    )
    ax.scatter([steps[-1]], [energies[-1]], color="black", s=20, zorder=5)
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel("Energy per site, E/N")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    save_figure(fig, figures / "figure-01-energy-per-site-vs-step")

    fig, ax = plt.subplots(figsize=(7.0, 3.6), constrained_layout=True)
    ax.plot(steps, step_seconds, color="#0072B2", linewidth=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Step time (seconds, log scale)")
    ax.grid(True, which="both", alpha=0.3)
    save_figure(fig, figures / "figure-02-step-time-vs-step")

    best_index = int(np.argmin(energies))
    summary = {
        "experiment": protocol["experiment"],
        "seed_count": 1,
        "seed": protocol["seed"],
        "chunking_enabled": False,
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(energies[best_index]),
        "best_energy_step": int(steps[best_index]),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "training_seconds": csv_seconds,
        "training_duration": duration(csv_seconds),
        "first_step_seconds": float(step_seconds[0]),
        "post_trace_median_step_seconds": float(np.median(step_seconds[1:])),
        "parameter_count": result["parameter_count"],
    }
    with (output / "numeric-summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    with (output / "numeric-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary.keys())
        writer.writeheader()
        writer.writerow(summary)

    (output / "analysis-report.md").write_text(
        f"""# Moss Square bare no-Marshall diagnostic

The unchanged Moss periodic model was run with chunking disabled under the
locked L={protocol['lattice_size']}, H={protocol['units']}, seed={protocol['seed']},
{protocol['samples_per_step']}-sample, {protocol['steps']}-step protocol.

| Metric | Value |
| --- | ---: |
| First sampled energy/site | {summary['first_energy_per_site']:.10f} |
| Final sampled energy/site | {summary['final_energy_per_site']:.10f} |
| Best sampled energy/site | {summary['best_energy_per_site']:.10f} (step {summary['best_energy_step']}) |
| Last-10 mean energy/site | {summary['last_10_mean_energy_per_site']:.10f} |
| Training time | {summary['training_seconds']:.3f} s ({summary['training_duration']}) |
| Trainable parameters | {summary['parameter_count']:,} |

This is one seed and a finite training budget. The final plotted energy is
sampled before update {protocol['steps']}; the saved checkpoint is after update
{protocol['steps']} and was not independently evaluated.
"""
    )
    (output / "stats-appendix.md").write_text(
        f"""# Statistical appendix

- Independent seeds: 1.
- Sequential rows: {len(rows)} correlated optimizer-step observations.
- Samples per row: {protocol['samples_per_step']}.
- Figure-1 ribbon: within-update local-energy SEM, not seed uncertainty.
- Chunking: disabled; all samples and bonds were evaluated in one vectorized call.
- No hypothesis test or architecture-ranking claim is supported.
"""
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
