"""Validate and compare the ResidualAdded and parent SineGRU runs."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parent
SINEGRU = PROJECT.parents[2]
PARENT_RUN = (
    SINEGRU
    / "experiments/L10_H64_A4_D8_G8_S100_T500_LR5e4_Seed101_GPU_20260829"
    / "results/l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260829"
)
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
COLORS = {"parent": "#0072B2", "residual": "#D55E00"}
LABELS = {
    "parent": "Parent SineGRU",
    "residual": "ResidualAdded",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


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


def read_run(run_dir):
    protocol = json.loads((run_dir / "protocol.json").read_text())
    result = json.loads((run_dir / "result.json").read_text())
    with (run_dir / "training.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames) != FIELDS:
            raise RuntimeError(f"unexpected columns in {run_dir / 'training.csv'}")
        rows = []
        for raw in reader:
            row = {field: float(raw[field]) for field in FIELDS}
            row["step"] = int(row["step"])
            rows.append(row)
    expected_steps = int(protocol["steps"])
    if len(rows) != expected_steps:
        raise RuntimeError(f"expected {expected_steps} rows in {run_dir}")
    if [row["step"] for row in rows] != list(range(1, expected_steps + 1)):
        raise RuntimeError(f"incomplete step sequence in {run_dir}")
    values = np.asarray([[row[field] for field in FIELDS[1:]] for row in rows])
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"non-finite value in {run_dir}")
    recorded_seconds = sum(row["step_seconds"] for row in rows)
    if not math.isclose(recorded_seconds, result["training_seconds"], abs_tol=1e-6):
        raise RuntimeError(f"timing mismatch in {run_dir}")
    return protocol, result, rows


def summarize(name, result, rows):
    energies = np.asarray([row["energy_per_site"] for row in rows])
    entropy = np.asarray([-row["mean_log_probability"] for row in rows])
    seconds = np.asarray([row["step_seconds"] for row in rows])
    return {
        "model": name,
        "parameter_count": int(result["parameter_count"]),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "last_50_sd_across_steps": float(np.std(energies[-50:], ddof=0)),
        "final_entropy_proxy_nats": float(entropy[-1]),
        "last_10_mean_entropy_proxy_nats": float(np.mean(entropy[-10:])),
        "training_seconds": float(result["training_seconds"]),
        "wall_seconds": float(result["wall_seconds"]),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
    }


def rolling(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    configure_matplotlib()
    residual_protocol, residual_result, residual_rows = read_run(args.run_dir)
    parent_protocol, parent_result, parent_rows = read_run(PARENT_RUN)
    if residual_protocol["seed"] != parent_protocol["seed"]:
        raise RuntimeError("seed mismatch")
    if residual_protocol["samples_per_step"] != parent_protocol["samples_per_step"]:
        raise RuntimeError("sample-count mismatch")
    if residual_protocol["steps"] != parent_protocol["steps"]:
        raise RuntimeError("step-count mismatch")
    if residual_protocol["learning_rate"] != parent_protocol["learning_rate"]:
        raise RuntimeError("learning-rate mismatch")
    runs = {"parent": parent_rows, "residual": residual_rows}
    summaries = {
        "parent": summarize("parent", parent_result, parent_rows),
        "residual": summarize("residual_added", residual_result, residual_rows),
    }
    comparison = {
        "primary_metric": "last_10_mean_energy_per_site",
        "lower_is_better": True,
        "seed_count_per_model": 1,
        "residual_minus_parent_last_10": (
            summaries["residual"]["last_10_mean_energy_per_site"]
            - summaries["parent"]["last_10_mean_energy_per_site"]
        ),
        "residual_minus_parent_last_50": (
            summaries["residual"]["last_50_mean_energy_per_site"]
            - summaries["parent"]["last_50_mean_energy_per_site"]
        ),
        "residual_minus_parent_final": (
            summaries["residual"]["final_energy_per_site"]
            - summaries["parent"]["final_energy_per_site"]
        ),
        "training_time_ratio_residual_over_parent": (
            summaries["residual"]["training_seconds"]
            / summaries["parent"]["training_seconds"]
        ),
        "parameter_increase": (
            summaries["residual"]["parameter_count"]
            - summaries["parent"]["parameter_count"]
        ),
        "inferential_statistics": False,
    }
    output = args.run_dir / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    steps = np.asarray([row["step"] for row in residual_rows])
    energies = np.asarray([row["energy_per_site"] for row in residual_rows])
    energy_std = np.asarray([row["energy_std_per_site"] for row in residual_rows])
    sem = energy_std / math.sqrt(int(residual_protocol["samples_per_step"]))

    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.fill_between(
        steps,
        energies - sem,
        energies + sem,
        color=COLORS["residual"],
        alpha=0.16,
        linewidth=0,
        label="Within-step Monte Carlo SEM",
    )
    ax.plot(
        steps,
        energies,
        color=COLORS["residual"],
        alpha=0.45,
        linewidth=0.8,
        label="Per-step energy",
    )
    ax.plot(
        steps[9:],
        rolling(energies),
        color=COLORS["residual"],
        linewidth=2.0,
        label="10-step moving mean",
    )
    ax.scatter([steps[-1]], [energies[-1]], color="black", s=20, zorder=5)
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel("Energy per site, E/N")
    ax.set_xlim(1, residual_protocol["steps"])
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-01-residual-added-energy-per-site-vs-step")

    fig, (full_ax, tail_ax) = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.5),
        constrained_layout=True,
    )
    for name in ("parent", "residual"):
        curve = np.asarray([row["energy_per_site"] for row in runs[name]])
        moving = rolling(curve)
        moving_steps = steps[9:]
        full_ax.plot(steps, curve, color=COLORS[name], alpha=0.14, linewidth=0.6)
        full_ax.plot(
            moving_steps,
            moving,
            color=COLORS[name],
            linewidth=1.9,
            label=LABELS[name],
        )
        tail_ax.plot(steps[349:], curve[349:], color=COLORS[name], alpha=0.18, linewidth=0.65)
        tail_ax.plot(
            moving_steps[moving_steps >= 350],
            moving[moving_steps >= 350],
            color=COLORS[name],
            linewidth=1.9,
        )
    full_ax.set_xlabel("Training step")
    full_ax.set_ylabel("Energy per site, E/N")
    full_ax.set_xlim(1, residual_protocol["steps"])
    full_ax.grid(True, alpha=0.25)
    full_ax.legend(loc="best")
    full_ax.text(0.02, 0.97, "a", transform=full_ax.transAxes, va="top", fontweight="bold")
    tail_ax.set_xlabel("Training step (tail)")
    tail_ax.set_xlim(350, residual_protocol["steps"])
    tail_ax.grid(True, alpha=0.25)
    tail_ax.text(0.02, 0.97, "b", transform=tail_ax.transAxes, va="top", fontweight="bold")
    save_figure(fig, figures / "figure-02-parent-vs-residual-added-energy")

    fig, (curve_ax, total_ax) = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.4),
        constrained_layout=True,
    )
    for name in ("parent", "residual"):
        seconds = np.asarray([row["step_seconds"] for row in runs[name]])
        curve_ax.plot(steps, seconds, color=COLORS[name], linewidth=1.0, label=LABELS[name])
    curve_ax.set_yscale("log")
    curve_ax.set_xlabel("Training step")
    curve_ax.set_ylabel("Step time (s, log scale)")
    curve_ax.grid(True, which="both", alpha=0.25)
    curve_ax.legend(loc="best")
    names = ("parent", "residual")
    totals = [summaries[name]["training_seconds"] for name in names]
    bars = total_ax.bar(
        np.arange(2),
        totals,
        color=[COLORS[name] for name in names],
        width=0.62,
    )
    total_ax.set_xticks(np.arange(2), ["Parent", "ResidualAdded"])
    total_ax.set_ylabel("Recorded training time (s)")
    total_ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, totals):
        total_ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    save_figure(fig, figures / "figure-03-training-time-comparison")

    write_csv(output / "numeric-summary.csv", [summaries[name] for name in names])
    combined = []
    for name in names:
        combined.extend({"model": name, **row} for row in runs[name])
    write_csv(output / "combined-training.csv", combined)
    (output / "numeric-summary.json").write_text(
        json.dumps({"summaries": summaries, "comparison": comparison}, indent=2)
        + "\n"
    )
    delta = comparison["residual_minus_parent_last_10"]
    direction = "lower" if delta < 0.0 else "higher"
    (output / "analysis-report.md").write_text(
        f"""# ResidualAdded one-seed matched comparison

The ResidualAdded model differs from the parent only by two zero-initialized
`[8,64]` affine spin residual matrices (`+1,024` trainable parameters). Both
runs use periodic L=10, 100 samples/update, 500 Adam updates, learning rate
5e-4, seed 101, a complex phase head, and no Marshall/U(1)/C4v/parity or
gradient/probability clipping.

| Model | Parameters | Final E/site | Best E/site | Last-10 mean | Last-50 mean | Time (s) | Median later step (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | {summaries['parent']['parameter_count']:,} | {summaries['parent']['final_energy_per_site']:.10f} | {summaries['parent']['best_energy_per_site']:.10f} | {summaries['parent']['last_10_mean_energy_per_site']:.10f} | {summaries['parent']['last_50_mean_energy_per_site']:.10f} | {summaries['parent']['training_seconds']:.3f} | {summaries['parent']['post_trace_median_step_seconds']:.4f} |
| ResidualAdded | {summaries['residual']['parameter_count']:,} | {summaries['residual']['final_energy_per_site']:.10f} | {summaries['residual']['best_energy_per_site']:.10f} | {summaries['residual']['last_10_mean_energy_per_site']:.10f} | {summaries['residual']['last_50_mean_energy_per_site']:.10f} | {summaries['residual']['training_seconds']:.3f} | {summaries['residual']['post_trace_median_step_seconds']:.4f} |

ResidualAdded is `{abs(delta):.10f}/site` {direction} than the parent on the
predeclared last-10 training metric. Its recorded training-time ratio is
`{comparison['training_time_ratio_residual_over_parent']:.3f}x`.

## Claim candidate

- Claim: Under this exact one-seed finite-budget protocol, adding the direct
  affine spin residual changed the last-10 training energy by
  `{delta:+.10f}/site` relative to the matched parent.
  - Source evidence: both complete 500-row CSV files and Figure 2.
  - Allowed wording: descriptive matched-seed training result.
  - Forbidden stronger wording: statistically significant improvement or a
    general expressivity/performance conclusion.
  - Uncertainty: one seed, correlated optimizer steps, and no independent
    post-checkpoint evaluation.
  - Next check: repeat matched seeds and evaluate fixed checkpoint samples.
  - Decision: keep only as a finite-budget ablation result.
"""
    )
    (output / "stats-appendix.md").write_text(
        f"""# Statistical appendix

- Independent seeds per model: 1.
- Sequential rows per model: {residual_protocol['steps']} correlated optimizer states.
- Monte Carlo samples per update: {residual_protocol['samples_per_step']}.
- Primary metric: last-10 mean training energy/site; lower is better.
- Figure-1 ribbon: within-step local-energy SEM, not between-seed uncertainty.
- Rows filtered or downsampled: none.
- Inferential tests, confidence intervals, and between-seed effect sizes: not valid.
- Independent post-checkpoint evaluation: not performed.
"""
    )
    (output / "figure-catalog.md").write_text(
        f"""# Figure catalog

## Figure 1: ResidualAdded energy per site versus training step

- Files: `figures/figure-01-residual-added-energy-per-site-vs-step.pdf`, `.svg`, `.png`.
- Purpose: record the complete requested ResidualAdded training trajectory.
- Data: all 500 ResidualAdded rows; no filtering or downsampling.
- Caption requirements: state energy-before-update semantics, 100 samples/update,
  the 10-step moving mean, and that the ribbon is within-step Monte Carlo SEM.
- Observation: final E/N={summaries['residual']['final_energy_per_site']:.6f};
  last-10 mean E/N={summaries['residual']['last_10_mean_energy_per_site']:.6f}.
- Interpretation: one-seed optimization behavior only.
- Decision impact: establishes whether the residual route merits replication.

## Figure 2: Parent versus ResidualAdded energy

- Files: `figures/figure-02-parent-vs-residual-added-energy.pdf`, `.svg`, `.png`.
- Purpose: compare the isolated residual addition with its matched parent.
- Data: every training row from both seed-101 runs.
- Caption requirements: emphasize identical protocols and one-seed limitation.
- Observation: ResidualAdded minus parent last-10 E/N={delta:+.6f}.
- Interpretation: descriptive ablation, not inferential evidence.
- Decision impact: lower values favor retaining the route for multi-seed testing.

## Figure 3: Training-time comparison

- Files: `figures/figure-03-training-time-comparison.pdf`, `.svg`, `.png`.
- Purpose: separate first-step tracing and recurring update cost, then compare totals.
- Data: synchronized per-step times from both runs.
- Caption requirements: identify the logarithmic step-time panel and RTX 4090 D.
- Observation: total-time ratio={comparison['training_time_ratio_residual_over_parent']:.3f}x.
- Interpretation: records implementation cost under the matched GPU protocol.
- Decision impact: quantifies replication budget.
"""
    )
    print(json.dumps({"summaries": summaries, "comparison": comparison}, indent=2))


if __name__ == "__main__":
    main()
