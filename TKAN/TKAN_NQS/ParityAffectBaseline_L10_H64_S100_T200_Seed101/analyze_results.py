"""Validate the completed run and create its energy and runtime artifacts."""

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


def save_figure(fig, output_stem):
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def format_duration(seconds):
    hours, remainder = divmod(seconds, 3600.0)
    minutes, secs = divmod(remainder, 60.0)
    if hours >= 1.0:
        return f"{int(hours)} h {int(minutes)} min {secs:.1f} s"
    return f"{int(minutes)} min {secs:.1f} s"


def main():
    args = parse_args()
    protocol = json.loads((args.run_dir / "protocol.json").read_text())
    result = json.loads((args.run_dir / "result.json").read_text())
    raw_rows = read_rows(args.run_dir / "training.csv")

    expected_rows = int(protocol["steps"])
    if len(raw_rows) != expected_rows:
        raise RuntimeError(f"expected {expected_rows} training rows, found {len(raw_rows)}")

    steps = np.asarray([int(row["step"]) for row in raw_rows], dtype=np.int64)
    expected_steps = np.arange(1, expected_rows + 1, dtype=np.int64)
    if not np.array_equal(steps, expected_steps):
        raise RuntimeError("training steps are not the complete sequence 1..steps")

    numeric_fields = (
        "energy_per_site",
        "energy_std_per_site",
        "energy_imaginary_per_site",
        "loss",
        "mean_log_probability",
        "learning_rate",
        "step_seconds",
    )
    columns = {
        field: np.asarray([float(row[field]) for row in raw_rows], dtype=np.float64)
        for field in numeric_fields
    }
    for field, values in columns.items():
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"non-finite values found in {field}")

    if protocol["arm"] != "baseline":
        raise RuntimeError(f"expected baseline arm, found {protocol['arm']}")
    if int(protocol["lattice_size"]) != 10 or int(protocol["units"]) != 64:
        raise RuntimeError("run does not match the requested L=10, H=64 protocol")
    if int(protocol["samples_per_step"]) != 100 or expected_rows != 200:
        raise RuntimeError("run does not match the requested samples/steps protocol")
    if not math.isclose(float(protocol["learning_rate"]), 5e-4, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError("run does not use the requested 5e-4 learning rate")

    energies = columns["energy_per_site"]
    energy_sem = columns["energy_std_per_site"] / math.sqrt(
        int(protocol["samples_per_step"])
    )
    step_seconds = columns["step_seconds"]
    csv_training_seconds = float(np.sum(step_seconds))
    if not math.isclose(
        csv_training_seconds,
        float(result["training_seconds"]),
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise RuntimeError("result training_seconds does not equal the CSV step-time sum")

    analysis_root = args.run_dir / "analysis-output"
    figures_root = analysis_root / "figures"
    figures_root.mkdir(parents=True, exist_ok=True)

    rolling_window = 10
    rolling = np.convolve(
        energies, np.ones(rolling_window, dtype=np.float64) / rolling_window, mode="valid"
    )
    rolling_steps = steps[rolling_window - 1 :]

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    raw_color = "#56B4E9"
    mean_color = "#D55E00"
    ax.fill_between(
        steps,
        energies - energy_sem,
        energies + energy_sem,
        color=raw_color,
        alpha=0.18,
        linewidth=0,
        label="Within-step MC SEM",
    )
    ax.plot(
        steps,
        energies,
        color=raw_color,
        linewidth=0.9,
        alpha=0.72,
        label="Per-step energy estimate",
    )
    ax.plot(
        rolling_steps,
        rolling,
        color=mean_color,
        linewidth=2.0,
        label="10-step moving mean",
    )
    ax.scatter(
        [steps[-1]],
        [energies[-1]],
        color="black",
        s=20,
        zorder=5,
        label=f"Final: {energies[-1]:.4f}",
    )
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel("Energy per site, E/N")
    ax.set_xlim(1, expected_rows)
    ax.grid(True, color="#B0B0B0", linewidth=0.6, alpha=0.3)
    ax.legend(loc="best", frameon=False)
    save_figure(fig, figures_root / "figure-01-energy-per-site-vs-step")

    post_trace = step_seconds[1:]
    post_trace_median = float(np.median(post_trace))
    fig, ax = plt.subplots(figsize=(7.0, 3.6), constrained_layout=True)
    ax.plot(steps, step_seconds, color="#0072B2", linewidth=1.2)
    ax.axhline(
        post_trace_median,
        color="#D55E00",
        linestyle="--",
        linewidth=1.4,
        label=f"Post-trace median: {post_trace_median:.2f} s",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Step time (seconds, log scale)")
    ax.grid(True, which="both", color="#B0B0B0", linewidth=0.6, alpha=0.3)
    ax.legend(loc="best", frameon=False)
    save_figure(fig, figures_root / "figure-02-step-time-vs-step")

    summary = {
        "experiment": protocol["experiment"],
        "seed_count": 1,
        "seed": int(protocol["seed"]),
        "training_rows": len(raw_rows),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(steps[int(np.argmin(energies))]),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "training_seconds": csv_training_seconds,
        "training_duration": format_duration(csv_training_seconds),
        "training_wall_seconds": float(result["training_wall_seconds"]),
        "total_wall_seconds": float(result["wall_seconds"]),
        "first_step_trace_seconds": float(step_seconds[0]),
        "post_trace_step_median_seconds": post_trace_median,
        "post_trace_step_mean_seconds": float(np.mean(post_trace)),
        "parameter_count": int(result["parameter_count"]),
        "max_absolute_imaginary_energy_per_site": float(
            np.max(np.abs(columns["energy_imaginary_per_site"]))
        ),
    }
    with (analysis_root / "numeric-summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    with (analysis_root / "numeric-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary.keys())
        writer.writeheader()
        writer.writerow(summary)

    analysis_report = f"""# parityAffect L10 H64 baseline analysis

## Analysis question

For the unchanged, feature-free parityAffect baseline at seed {summary['seed']},
how does the sampled training energy per site evolve over 200 Adam updates, and
how much wall-clock training time is required on the recorded GPU run?

## Exact result

| Metric | Value |
| --- | ---: |
| First sampled energy/site | {summary['first_energy_per_site']:.10f} |
| Final sampled energy/site | {summary['final_energy_per_site']:.10f} |
| Best sampled energy/site | {summary['best_energy_per_site']:.10f} (step {summary['best_energy_step']}) |
| Last-10 mean energy/site | {summary['last_10_mean_energy_per_site']:.10f} |
| Last-20 mean energy/site | {summary['last_20_mean_energy_per_site']:.10f} |
| Training time | {summary['training_seconds']:.3f} s ({summary['training_duration']}) |
| Training-loop wall time | {summary['training_wall_seconds']:.3f} s |
| Total runner wall time | {summary['total_wall_seconds']:.3f} s |
| First traced step | {summary['first_step_trace_seconds']:.3f} s |
| Median post-trace step | {summary['post_trace_step_median_seconds']:.3f} s |
| Trainable parameters | {summary['parameter_count']:,} |

## Interpretation

The energy curve is a 200-row sequence of on-policy Monte Carlo estimates. It
shows finite-budget optimization for this one initialization; it is not an
independent-seed uncertainty estimate or a post-training 10,000-sample energy.
The checkpoint is after update 200, while the last plotted energy was sampled
immediately before update 200.

## Claim candidates

- Claim:
  - Source evidence: `training.csv`, `result.json`, and figure 1.
  - Allowed wording: At seed {summary['seed']} under the locked 200-step protocol, the parityAffect H64 baseline reached a final sampled energy/site of {summary['final_energy_per_site']:.8f} and required {summary['training_duration']} of training time.
  - Forbidden stronger wording: This is the converged L10 ground-state energy, or the architecture generally achieves this energy.
  - Uncertainty: One seed, correlated training steps, 100 samples per update, and no separate post-checkpoint evaluation.
  - Next check: Repeat matched seeds and evaluate each saved checkpoint with an independently declared large sample count.
  - Decision: keep as a finite-budget single-seed diagnostic.
"""
    (analysis_root / "analysis-report.md").write_text(analysis_report)

    stats_appendix = f"""# Statistical appendix

- Unit of analysis: one training run (seed {summary['seed']}).
- Number of independent seeds: 1.
- Sequential energy rows: {len(raw_rows)}; these are correlated optimizer-step observations, not independent replicates.
- Per-step samples: {protocol['samples_per_step']}.
- The figure-1 ribbon is +/- one within-update Monte Carlo standard error, computed as the local-energy standard deviation divided by sqrt({protocol['samples_per_step']}). It is not seed uncertainty.
- No hypothesis test, confidence interval over seeds, multiple-comparison correction, or architecture ranking is valid from this run alone.
- Completeness checks: exact steps 1..{len(raw_rows)}, all numeric fields finite, requested protocol matched, and CSV step-time sum equals `result.json` training time.
- Maximum absolute sampled imaginary energy/site: {summary['max_absolute_imaginary_energy_per_site']:.10e}.
"""
    (analysis_root / "stats-appendix.md").write_text(stats_appendix)

    figure_catalog = f"""# Figure catalog

## Figure 1: energy per site versus training step

- Files: `figures/figure-01-energy-per-site-vs-step.pdf`, `.svg`, `.png`.
- Purpose: record optimization dynamics under the exact requested protocol.
- Data source: `training.csv`, all {len(raw_rows)} rows.
- Caption: Sampled energy per site of the feature-free parityAffect H64 baseline on the periodic 10x10 square Heisenberg model, seed {summary['seed']}, 100 samples/update, 200 updates, Adam learning rate 5e-4. The thin line is the raw per-step estimate, the orange line is a 10-step moving mean, and the ribbon is +/- one within-step Monte Carlo SEM (not seed uncertainty). Energies are sampled before each labeled update.
- Observation: inspect the raw curve, moving mean, and final marker; do not read the ribbon as between-run variability.
- Implication: this is the directly requested finite-budget optimization record, not a convergence or general model-ranking claim.

## Figure 2: step time versus training step

- Files: `figures/figure-02-step-time-vs-step.pdf`, `.svg`, `.png`.
- Purpose: distinguish the first TensorFlow tracing/compilation cost from steady post-trace step times.
- Data source: `training.csv`, `step_seconds`.
- Caption: Per-update wall time for the same run, shown on a logarithmic y-axis. The dashed line is the post-first-step median ({summary['post_trace_step_median_seconds']:.3f} s); total recorded training time is {summary['training_duration']}.
- Observation: the first traced step and post-trace timing should be interpreted separately.
- Implication: future run budgets should use post-trace timing plus a one-time trace cost, not the overall mean alone.
"""
    (analysis_root / "figure-catalog.md").write_text(figure_catalog)

    figure_qa = """# Figure QA

- PASS: figure source contains exactly 200 sequential training rows.
- PASS: PDF, SVG, and 600-DPI PNG exports were generated for both figures.
- PASS: raw energy values are plotted without dropping or replacing non-finite rows.
- PASS: the moving-average window and uncertainty ribbon meaning are disclosed.
- PASS: the color palette is color-vision-friendly and the raw/smoothed curves differ in both color and line weight.
- PASS: runtime uses a logarithmic y-axis and labels the post-trace median.
"""
    (analysis_root / "FIGURE_QA.md").write_text(figure_qa)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
