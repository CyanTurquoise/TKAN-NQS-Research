"""Validate and compare the parent and both near-60K SineGRU options."""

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
COLORS = {"parent": "#0072B2", "branch_d12": "#D55E00", "hidden_h66": "#009E73"}
LABELS = {
    "parent": "Parent H64 D8",
    "branch_d12": "Branch-widened H64 D12",
    "hidden_h66": "Hidden-widened H66 D8",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch-run", type=Path, required=True)
    parser.add_argument("--hidden-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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
            raise RuntimeError(f"unexpected columns in {run_dir}")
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
    if not math.isclose(
        sum(row["step_seconds"] for row in rows),
        result["training_seconds"],
        abs_tol=1e-6,
    ):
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


def standalone_figure(name, rows, protocol, figures, filename):
    steps = np.asarray([row["step"] for row in rows])
    energies = np.asarray([row["energy_per_site"] for row in rows])
    sem = np.asarray([row["energy_std_per_site"] for row in rows]) / math.sqrt(
        int(protocol["samples_per_step"])
    )
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.fill_between(
        steps,
        energies - sem,
        energies + sem,
        color=COLORS[name],
        alpha=0.16,
        linewidth=0,
        label="Within-step Monte Carlo SEM",
    )
    ax.plot(steps, energies, color=COLORS[name], alpha=0.44, linewidth=0.8, label="Per-step energy")
    ax.plot(steps[9:], rolling(energies), color=COLORS[name], linewidth=2.0, label="10-step moving mean")
    ax.scatter([steps[-1]], [energies[-1]], color="black", s=20, zorder=5)
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel("Energy per site, E/N")
    ax.set_xlim(1, protocol["steps"])
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / filename)


def main():
    args = parse_args()
    configure_matplotlib()
    parent_protocol, parent_result, parent_rows = read_run(PARENT_RUN)
    branch_protocol, branch_result, branch_rows = read_run(args.branch_run)
    hidden_protocol, hidden_result, hidden_rows = read_run(args.hidden_run)
    protocols = {
        "parent": parent_protocol,
        "branch_d12": branch_protocol,
        "hidden_h66": hidden_protocol,
    }
    runs = {
        "parent": parent_rows,
        "branch_d12": branch_rows,
        "hidden_h66": hidden_rows,
    }
    for field in (
        "lattice_size",
        "samples_per_step",
        "steps",
        "learning_rate",
        "seed",
        "use_complex",
        "apply_marshall_sign",
        "h_symmetries_u1",
        "l_symmetries_c4v",
        "spin_parity",
        "gradient_clip",
        "probability_clipping",
    ):
        if branch_protocol[field] != parent_protocol[field]:
            raise RuntimeError(f"branch protocol mismatch for {field}")
        if hidden_protocol[field] != parent_protocol[field]:
            raise RuntimeError(f"hidden protocol mismatch for {field}")
    summaries = {
        "parent": summarize("parent", parent_result, parent_rows),
        "branch_d12": summarize("branch_d12", branch_result, branch_rows),
        "hidden_h66": summarize("hidden_h66", hidden_result, hidden_rows),
    }
    comparison = {
        "primary_metric": "last_10_mean_energy_per_site",
        "lower_is_better": True,
        "seed_count_per_model": 1,
        "branch_minus_parent_last_10": (
            summaries["branch_d12"]["last_10_mean_energy_per_site"]
            - summaries["parent"]["last_10_mean_energy_per_site"]
        ),
        "hidden_minus_parent_last_10": (
            summaries["hidden_h66"]["last_10_mean_energy_per_site"]
            - summaries["parent"]["last_10_mean_energy_per_site"]
        ),
        "branch_minus_hidden_last_10": (
            summaries["branch_d12"]["last_10_mean_energy_per_site"]
            - summaries["hidden_h66"]["last_10_mean_energy_per_site"]
        ),
        "branch_time_ratio_over_parent": (
            summaries["branch_d12"]["training_seconds"]
            / summaries["parent"]["training_seconds"]
        ),
        "hidden_time_ratio_over_parent": (
            summaries["hidden_h66"]["training_seconds"]
            / summaries["parent"]["training_seconds"]
        ),
        "inferential_statistics": False,
    }
    figures = args.output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    standalone_figure(
        "branch_d12",
        branch_rows,
        branch_protocol,
        figures,
        "figure-01-branch-d12-energy-per-site-vs-step",
    )
    standalone_figure(
        "hidden_h66",
        hidden_rows,
        hidden_protocol,
        figures,
        "figure-02-hidden-h66-energy-per-site-vs-step",
    )

    steps = np.asarray([row["step"] for row in parent_rows])
    fig, (full_ax, tail_ax) = plt.subplots(1, 2, figsize=(7.2, 3.5), constrained_layout=True)
    for name in ("parent", "branch_d12", "hidden_h66"):
        curve = np.asarray([row["energy_per_site"] for row in runs[name]])
        moving = rolling(curve)
        moving_steps = steps[9:]
        full_ax.plot(steps, curve, color=COLORS[name], alpha=0.11, linewidth=0.55)
        full_ax.plot(moving_steps, moving, color=COLORS[name], linewidth=1.8, label=LABELS[name])
        tail_ax.plot(steps[349:], curve[349:], color=COLORS[name], alpha=0.14, linewidth=0.6)
        tail_ax.plot(
            moving_steps[moving_steps >= 350],
            moving[moving_steps >= 350],
            color=COLORS[name],
            linewidth=1.8,
        )
    full_ax.set_xlabel("Training step")
    full_ax.set_ylabel("Energy per site, E/N")
    full_ax.set_xlim(1, parent_protocol["steps"])
    full_ax.grid(True, alpha=0.25)
    full_ax.legend(loc="best")
    full_ax.text(0.02, 0.97, "a", transform=full_ax.transAxes, va="top", fontweight="bold")
    tail_ax.set_xlabel("Training step (tail)")
    tail_ax.set_xlim(350, parent_protocol["steps"])
    tail_ax.grid(True, alpha=0.25)
    tail_ax.text(0.02, 0.97, "b", transform=tail_ax.transAxes, va="top", fontweight="bold")
    save_figure(fig, figures / "figure-03-parent-and-near60k-energy-comparison")

    fig, (curve_ax, total_ax) = plt.subplots(1, 2, figsize=(7.2, 3.4), constrained_layout=True)
    names = ("parent", "branch_d12", "hidden_h66")
    for name in names:
        seconds = np.asarray([row["step_seconds"] for row in runs[name]])
        curve_ax.plot(steps, seconds, color=COLORS[name], linewidth=0.95, label=LABELS[name])
    curve_ax.set_yscale("log")
    curve_ax.set_xlabel("Training step")
    curve_ax.set_ylabel("Step time (s, log scale)")
    curve_ax.grid(True, which="both", alpha=0.25)
    curve_ax.legend(loc="best")
    totals = [summaries[name]["training_seconds"] for name in names]
    bars = total_ax.bar(
        np.arange(3),
        totals,
        color=[COLORS[name] for name in names],
        width=0.62,
    )
    total_ax.set_xticks(np.arange(3), ["Parent", "D12", "H66"])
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
    save_figure(fig, figures / "figure-04-training-time-comparison")

    write_csv(args.output / "numeric-summary.csv", [summaries[name] for name in names])
    combined = []
    for name in names:
        combined.extend({"model": name, **row} for row in runs[name])
    write_csv(args.output / "combined-training.csv", combined)
    (args.output / "numeric-summary.json").write_text(
        json.dumps({"summaries": summaries, "comparison": comparison}, indent=2)
        + "\n"
    )
    best_name = min(names, key=lambda name: summaries[name]["last_10_mean_energy_per_site"])
    (args.output / "analysis-report.md").write_text(
        f"""# Near-60K SineGRU one-seed comparison

The two options were tested against the parent under the same periodic L=10,
100-sample, 500-step, Adam 5e-4, seed-101 complex-wavefunction protocol. All
Marshall/U(1)/C4v/parity and gradient/probability clipping options were off.

| Model | H | D | Parameters | Final E/site | Best E/site | Last-10 mean | Last-50 mean | Time (s) | Median later step (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 64 | 8 | {summaries['parent']['parameter_count']:,} | {summaries['parent']['final_energy_per_site']:.10f} | {summaries['parent']['best_energy_per_site']:.10f} | {summaries['parent']['last_10_mean_energy_per_site']:.10f} | {summaries['parent']['last_50_mean_energy_per_site']:.10f} | {summaries['parent']['training_seconds']:.3f} | {summaries['parent']['post_trace_median_step_seconds']:.4f} |
| Branch D12 | 64 | 12 | {summaries['branch_d12']['parameter_count']:,} | {summaries['branch_d12']['final_energy_per_site']:.10f} | {summaries['branch_d12']['best_energy_per_site']:.10f} | {summaries['branch_d12']['last_10_mean_energy_per_site']:.10f} | {summaries['branch_d12']['last_50_mean_energy_per_site']:.10f} | {summaries['branch_d12']['training_seconds']:.3f} | {summaries['branch_d12']['post_trace_median_step_seconds']:.4f} |
| Hidden H66 | 66 | 8 | {summaries['hidden_h66']['parameter_count']:,} | {summaries['hidden_h66']['final_energy_per_site']:.10f} | {summaries['hidden_h66']['best_energy_per_site']:.10f} | {summaries['hidden_h66']['last_10_mean_energy_per_site']:.10f} | {summaries['hidden_h66']['last_50_mean_energy_per_site']:.10f} | {summaries['hidden_h66']['training_seconds']:.3f} | {summaries['hidden_h66']['post_trace_median_step_seconds']:.4f} |

The lowest one-seed last-10 training metric is `{best_name}`. Relative to the
parent, Branch D12 changes it by
`{comparison['branch_minus_parent_last_10']:+.10f}/site`, while Hidden H66
changes it by `{comparison['hidden_minus_parent_last_10']:+.10f}/site`.

## Claim candidate

- Claim: Under this exact one-seed finite-budget protocol, Branch D12 and Hidden
  H66 changed the parent last-10 training energy by the values reported above.
  - Source evidence: three complete 500-row trajectories and Figure 3.
  - Allowed wording: descriptive parameter-allocation comparison for seed 101.
  - Forbidden stronger wording: statistically significant superiority or a
    general conclusion that branch or hidden widening is more expressive.
  - Uncertainty: one seed, correlated optimizer steps, and no independent
    post-checkpoint evaluation.
  - Next check: replicate the retained option and parent with matched seeds.
  - Decision: keep only as a finite-budget screening result.
"""
    )
    (args.output / "stats-appendix.md").write_text(
        """# Statistical appendix

- Independent seeds per model: 1.
- Sequential rows per model: 500 correlated optimizer states.
- Monte Carlo samples per update: 100.
- Primary metric: last-10 mean training energy/site; lower is better.
- Standalone ribbons: within-step local-energy SEM, not between-seed uncertainty.
- Moving means: arithmetic 10-step windows for visualization only.
- Rows filtered or downsampled: none.
- Inferential tests, confidence intervals, and between-seed effect sizes: not valid.
- Independent post-checkpoint evaluation: not performed.
"""
    )
    (args.output / "figure-catalog.md").write_text(
        f"""# Figure catalog

## Figures 1 and 2: Standalone option trajectories

- Files: `figure-01-branch-d12-energy-per-site-vs-step.*` and
  `figure-02-hidden-h66-energy-per-site-vs-step.*`.
- Purpose: record every requested energy-per-site training trajectory.
- Data: all 500 rows per option; no filtering or downsampling.
- Caption requirements: energy-before-update semantics, 100 samples/update,
  10-step moving mean, and within-step Monte Carlo SEM ribbon.
- Interpretation: one-seed optimization behavior only.

## Figure 3: Parent and near-60K options

- Files: `figure-03-parent-and-near60k-energy-comparison.*`.
- Purpose: compare full dynamics and the steps-350-to-500 tail.
- Data: all 500 rows from all three models.
- Observation: D12-parent delta={comparison['branch_minus_parent_last_10']:+.6f};
  H66-parent delta={comparison['hidden_minus_parent_last_10']:+.6f} per site.
- Interpretation: descriptive matched-seed screening, not inferential evidence.
- Decision impact: determines which option, if any, merits seed replication.

## Figure 4: Training-time comparison

- Files: `figure-04-training-time-comparison.*`.
- Purpose: compare tracing, recurring update cost, and total recorded time.
- Data: synchronized per-step timing from all three GPU runs.
- Caption requirements: identify the logarithmic step-time panel and RTX 4090 D.
- Interpretation: implementation cost under the matched protocol.
"""
    )
    print(json.dumps({"summaries": summaries, "comparison": comparison}, indent=2))


if __name__ == "__main__":
    main()
