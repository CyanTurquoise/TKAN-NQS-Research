"""Validate and compare the HiddenProjection and parent SineGRU runs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parent
HIDDEN_PROJECTION = PROJECT.parents[1]
SINEGRU = HIDDEN_PROJECTION.parent
PARENT_RUN = (
    SINEGRU
    / "experiments/L10_H64_A4_D8_G8_S100_T500_LR5e4_Seed101_GPU_20260829"
    / "results/l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260829"
)
PARENT_PROJECT = PARENT_RUN.parents[1]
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
MATCHED_PROTOCOL_FIELDS = (
    "lattice_size",
    "num_spins",
    "boundary_condition",
    "hamiltonian",
    "j",
    "num_bonds",
    "hidden_units",
    "branch_input_dim",
    "branch_output_dim",
    "grid_size",
    "num_branches",
    "samples_per_step",
    "steps",
    "learning_rate",
    "learning_rate_schedule",
    "optimizer",
    "gradient_clip",
    "seed",
    "use_complex",
    "apply_marshall_sign",
    "h_symmetries_u1",
    "l_symmetries_c4v",
    "spin_parity",
    "local_energy_batching",
    "connected_configurations_per_step",
    "probability_clipping",
    "evaluation_performed",
    "energy_row_semantics",
)
COLORS = {"parent": "#0072B2", "hidden": "#D55E00"}
LABELS = {
    "parent": "Parent SineGRU",
    "hidden": "HiddenProjection",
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


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_source_hashes(protocol, source_paths):
    recorded = protocol["source_dependencies"]
    if set(recorded) != set(source_paths):
        raise RuntimeError("source dependency set does not match current audit map")
    mismatches = {
        name: {"recorded": recorded[name], "current": sha256(path)}
        for name, path in source_paths.items()
        if recorded[name] != sha256(path)
    }
    if mismatches:
        raise RuntimeError(f"source hash mismatch: {mismatches}")


def read_run(run_dir):
    protocol = json.loads((run_dir / "protocol.json").read_text())
    result = json.loads((run_dir / "result.json").read_text())
    for key, value in protocol.items():
        if result.get(key) != value:
            raise RuntimeError(f"protocol/result mismatch for {key} in {run_dir}")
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
    cumulative = np.asarray(
        [row["cumulative_training_seconds"] for row in rows],
        dtype=np.float64,
    )
    if not np.all(np.diff(cumulative) > 0.0):
        raise RuntimeError(f"non-increasing cumulative time in {run_dir}")
    recorded_seconds = sum(row["step_seconds"] for row in rows)
    if not math.isclose(recorded_seconds, result["training_seconds"], abs_tol=1e-6):
        raise RuntimeError(f"timing mismatch in {run_dir}")
    if not math.isclose(cumulative[-1], result["training_wall_seconds"], abs_tol=1e-3):
        raise RuntimeError(f"cumulative timing mismatch in {run_dir}")
    checkpoint_prefix = Path(result["checkpoint"])
    if not checkpoint_prefix.is_absolute():
        checkpoint_prefix = run_dir.parent.parent / checkpoint_prefix
    if not checkpoint_prefix.with_suffix(".index").exists():
        raise RuntimeError(f"missing checkpoint index for {run_dir}")
    return protocol, result, rows


def rolling(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def summarize(name, result, rows):
    energies = np.asarray([row["energy_per_site"] for row in rows])
    entropy = np.asarray([-row["mean_log_probability"] for row in rows])
    seconds = np.asarray([row["step_seconds"] for row in rows])
    moving = rolling(energies)
    best_index = int(np.argmin(energies))
    return {
        "model": name,
        "parameter_count": int(result["parameter_count"]),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_single_row_energy_per_site": float(energies[best_index]),
        "best_single_row_step": best_index + 1,
        "best_single_row_energy_std_per_site": float(
            rows[best_index]["energy_std_per_site"]
        ),
        "best_single_row_gradient_global_norm": float(
            rows[best_index]["gradient_global_norm"]
        ),
        "best_10_step_mean_energy_per_site": float(np.min(moving)),
        "best_10_step_mean_end_step": int(np.argmin(moving) + 10),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "last_50_sd_across_correlated_steps": float(
            np.std(energies[-50:], ddof=0)
        ),
        "final_entropy_proxy_nats": float(entropy[-1]),
        "last_10_mean_entropy_proxy_nats": float(np.mean(entropy[-10:])),
        "training_seconds": float(result["training_seconds"]),
        "training_wall_seconds": float(result["training_wall_seconds"]),
        "wall_seconds": float(result["wall_seconds"]),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "post_trace_steps_per_second": float(1.0 / np.mean(seconds[1:])),
    }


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


def plot_hidden_vs_step(figures, protocol, rows):
    steps = np.asarray([row["step"] for row in rows])
    energies = np.asarray([row["energy_per_site"] for row in rows])
    energy_std = np.asarray([row["energy_std_per_site"] for row in rows])
    sem = energy_std / math.sqrt(int(protocol["samples_per_step"]))
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.fill_between(
        steps,
        energies - sem,
        energies + sem,
        color=COLORS["hidden"],
        alpha=0.16,
        linewidth=0,
        label="Within-step Monte Carlo SEM",
    )
    ax.plot(
        steps,
        energies,
        color=COLORS["hidden"],
        alpha=0.42,
        linewidth=0.8,
        label="Per-step energy",
    )
    ax.plot(
        steps[9:],
        rolling(energies),
        color=COLORS["hidden"],
        linewidth=2.0,
        label="Trailing 10-step mean",
    )
    ax.scatter([steps[-1]], [energies[-1]], color="black", s=20, zorder=5)
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel("Energy per site, E/N")
    ax.set_xlim(1, protocol["steps"])
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-01-hidden-projection-energy-vs-step")


def plot_hidden_vs_time(figures, rows):
    times = np.asarray([row["cumulative_training_seconds"] for row in rows])
    energies = np.asarray([row["energy_per_site"] for row in rows])
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.plot(
        times,
        energies,
        color=COLORS["hidden"],
        alpha=0.42,
        linewidth=0.8,
        label="Per-step energy",
    )
    ax.plot(
        times[9:],
        rolling(energies),
        color=COLORS["hidden"],
        linewidth=2.0,
        label="Trailing 10-step mean",
    )
    ax.scatter([times[-1]], [energies[-1]], color="black", s=20, zorder=5)
    ax.set_xlabel("Cumulative recorded training time (s, includes tracing)")
    ax.set_ylabel("Energy per site, E/N")
    ax.set_xlim(0.0, times[-1] * 1.01)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-02-hidden-projection-energy-vs-time")


def plot_parent_comparison(figures, runs):
    fig, (step_ax, time_ax) = plt.subplots(
        1,
        2,
        figsize=(7.4, 3.5),
        constrained_layout=True,
    )
    for name in ("parent", "hidden"):
        rows = runs[name]
        steps = np.asarray([row["step"] for row in rows])
        times = np.asarray([row["cumulative_training_seconds"] for row in rows])
        energies = np.asarray([row["energy_per_site"] for row in rows])
        moving = rolling(energies)
        step_ax.plot(
            steps,
            energies,
            color=COLORS[name],
            alpha=0.12,
            linewidth=0.55,
        )
        step_ax.plot(
            steps[9:],
            moving,
            color=COLORS[name],
            linewidth=1.9,
            label=LABELS[name],
        )
        time_ax.plot(
            times,
            energies,
            color=COLORS[name],
            alpha=0.12,
            linewidth=0.55,
        )
        time_ax.plot(
            times[9:],
            moving,
            color=COLORS[name],
            linewidth=1.9,
            label=LABELS[name],
        )
    step_ax.set_xlabel("Training step")
    step_ax.set_ylabel("Energy per site, E/N")
    step_ax.set_xlim(1, 500)
    step_ax.grid(True, alpha=0.25)
    step_ax.legend(loc="best")
    step_ax.text(
        0.02,
        0.97,
        "a",
        transform=step_ax.transAxes,
        va="top",
        fontweight="bold",
    )
    time_ax.set_xlabel("Cumulative training time (s)")
    time_ax.grid(True, alpha=0.25)
    time_ax.legend(loc="best")
    time_ax.text(
        0.02,
        0.97,
        "b",
        transform=time_ax.transAxes,
        va="top",
        fontweight="bold",
    )
    save_figure(fig, figures / "figure-03-parent-vs-hidden-projection-energy")


def plot_timing(figures, runs, summaries):
    fig, (curve_ax, total_ax) = plt.subplots(
        1,
        2,
        figsize=(7.4, 3.5),
        constrained_layout=True,
    )
    for name in ("parent", "hidden"):
        steps = np.asarray([row["step"] for row in runs[name]])
        seconds = np.asarray([row["step_seconds"] for row in runs[name]])
        curve_ax.plot(
            steps,
            seconds,
            color=COLORS[name],
            linewidth=1.0,
            label=LABELS[name],
        )
    curve_ax.set_yscale("log")
    curve_ax.set_xlabel("Training step")
    curve_ax.set_ylabel("Step time (s, log scale)")
    curve_ax.grid(True, which="both", alpha=0.25)
    curve_ax.legend(loc="best")
    curve_ax.text(
        0.02,
        0.97,
        "a",
        transform=curve_ax.transAxes,
        va="top",
        fontweight="bold",
    )
    names = ("parent", "hidden")
    totals = [summaries[name]["training_seconds"] for name in names]
    bars = total_ax.bar(
        np.arange(2),
        totals,
        color=[COLORS[name] for name in names],
        width=0.62,
    )
    total_ax.set_xticks(np.arange(2), ["Parent", "HiddenProjection"])
    total_ax.set_ylabel("Recorded training time (s)")
    total_ax.grid(axis="y", alpha=0.25)
    total_ax.text(
        0.02,
        0.97,
        "b",
        transform=total_ax.transAxes,
        va="top",
        fontweight="bold",
    )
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


def main():
    args = parse_args()
    configure_matplotlib()
    hidden_protocol, hidden_result, hidden_rows = read_run(args.run_dir)
    parent_protocol, parent_result, parent_rows = read_run(PARENT_RUN)
    for field in MATCHED_PROTOCOL_FIELDS:
        if hidden_protocol[field] != parent_protocol[field]:
            raise RuntimeError(
                f"matched protocol field {field} differs: "
                f"{hidden_protocol[field]!r} != {parent_protocol[field]!r}"
            )
    if hidden_protocol["isolated_change"]["branch_hidden_kernel"] != [5, 256, 4]:
        raise RuntimeError("unexpected hidden-projection intervention")
    if hidden_result["parameter_count"] != 61_660:
        raise RuntimeError("unexpected HiddenProjection parameter count")
    if parent_result["parameter_count"] != 56_540:
        raise RuntimeError("unexpected parent parameter count")
    verify_source_hashes(
        hidden_protocol,
        {
            "SineGRU/HiddenProjection/model.py": HIDDEN_PROJECTION / "model.py",
            "SineGRU/HiddenProjection/nqs.py": HIDDEN_PROJECTION / "nqs.py",
            "SineGRU/model.py": SINEGRU / "model.py",
            "SineGRU/nqs.py": SINEGRU / "nqs.py",
            "experiment/physics.py": PROJECT / "physics.py",
            "experiment/train.py": PROJECT / "train.py",
            "experiment/protocol.py": PROJECT / "protocol.py",
            "experiment/run_experiment.py": PROJECT / "run_experiment.py",
        },
    )
    verify_source_hashes(
        parent_protocol,
        {
            "SineGRU/model.py": SINEGRU / "model.py",
            "SineGRU/nqs.py": SINEGRU / "nqs.py",
            "experiment/physics.py": PARENT_PROJECT / "physics.py",
            "experiment/train.py": PARENT_PROJECT / "train.py",
            "experiment/protocol.py": PARENT_PROJECT / "protocol.py",
            "experiment/run_experiment.py": PARENT_PROJECT / "run_experiment.py",
        },
    )
    runs = {"parent": parent_rows, "hidden": hidden_rows}
    summaries = {
        "parent": summarize("parent_sinegru", parent_result, parent_rows),
        "hidden": summarize(
            "hidden_projection_sinegru",
            hidden_result,
            hidden_rows,
        ),
    }
    comparison = {
        "primary_metric": "last_10_mean_energy_per_site",
        "lower_is_better": True,
        "independent_seed_count_per_model": 1,
        "hidden_minus_parent_last_10": (
            summaries["hidden"]["last_10_mean_energy_per_site"]
            - summaries["parent"]["last_10_mean_energy_per_site"]
        ),
        "hidden_minus_parent_last_50": (
            summaries["hidden"]["last_50_mean_energy_per_site"]
            - summaries["parent"]["last_50_mean_energy_per_site"]
        ),
        "hidden_minus_parent_final": (
            summaries["hidden"]["final_energy_per_site"]
            - summaries["parent"]["final_energy_per_site"]
        ),
        "training_time_ratio_hidden_over_parent": (
            summaries["hidden"]["training_seconds"]
            / summaries["parent"]["training_seconds"]
        ),
        "post_trace_mean_step_time_ratio_hidden_over_parent": (
            summaries["hidden"]["post_trace_mean_step_seconds"]
            / summaries["parent"]["post_trace_mean_step_seconds"]
        ),
        "parameter_increase": (
            summaries["hidden"]["parameter_count"]
            - summaries["parent"]["parameter_count"]
        ),
        "inferential_statistics_performed": False,
        "source_hashes_verified": True,
    }
    output = args.run_dir / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_hidden_vs_step(figures, hidden_protocol, hidden_rows)
    plot_hidden_vs_time(figures, hidden_rows)
    plot_parent_comparison(figures, runs)
    plot_timing(figures, runs, summaries)
    names = ("parent", "hidden")
    write_csv(output / "numeric-summary.csv", [summaries[name] for name in names])
    combined = []
    for name in names:
        combined.extend({"model": name, **row} for row in runs[name])
    write_csv(output / "combined-training.csv", combined)
    (output / "numeric-summary.json").write_text(
        json.dumps({"summaries": summaries, "comparison": comparison}, indent=2)
        + "\n"
    )
    delta = comparison["hidden_minus_parent_last_10"]
    direction = "lower" if delta < 0.0 else "higher"
    time_ratio = comparison["training_time_ratio_hidden_over_parent"]
    later_ratio = comparison["post_trace_mean_step_time_ratio_hidden_over_parent"]
    (output / "analysis-report.md").write_text(
        f"""# HiddenProjection one-seed matched comparison

## Analysis question

Does adding an independent `[256,4]` spatial-hidden projection to each of the
five SineKAN branches change the finite-budget training energy or runtime of the
parent SineGRU under an otherwise identical seed-101 protocol?

Both runs use periodic L=10, H=64, A=4, D=8, G=8, 100 samples/update, 500 Adam
updates, learning rate 5e-4, a learned complex phase head, and no Marshall,
U(1), C4v, parity, clipping, fallback, or independent checkpoint evaluation.
All matched protocol fields, source hashes, 500-row sequences, finite values,
monotonic clocks, and checkpoint files passed validation.

## Exact numeric summary

| Model | Parameters | Final E/site | Best single row | Best 10-step mean | Last-10 mean | Last-50 mean | Training time (s) | Later step median (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | {summaries['parent']['parameter_count']:,} | {summaries['parent']['final_energy_per_site']:.10f} | {summaries['parent']['best_single_row_energy_per_site']:.10f} | {summaries['parent']['best_10_step_mean_energy_per_site']:.10f} | {summaries['parent']['last_10_mean_energy_per_site']:.10f} | {summaries['parent']['last_50_mean_energy_per_site']:.10f} | {summaries['parent']['training_seconds']:.3f} | {summaries['parent']['post_trace_median_step_seconds']:.4f} |
| HiddenProjection | {summaries['hidden']['parameter_count']:,} | {summaries['hidden']['final_energy_per_site']:.10f} | {summaries['hidden']['best_single_row_energy_per_site']:.10f} | {summaries['hidden']['best_10_step_mean_energy_per_site']:.10f} | {summaries['hidden']['last_10_mean_energy_per_site']:.10f} | {summaries['hidden']['last_50_mean_energy_per_site']:.10f} | {summaries['hidden']['training_seconds']:.3f} | {summaries['hidden']['post_trace_median_step_seconds']:.4f} |

## Key observations

- HiddenProjection is `{abs(delta):.10f}/site` {direction} than the parent on
  the predeclared last-10 training metric (`hidden - parent = {delta:+.10f}`).
- It adds exactly `{comparison['parameter_increase']:,}` trainables: 1,024 per
  branch across five branches.
- Recorded training time is `{time_ratio:.3f}x` the parent, while mean
  post-trace step time is `{later_ratio:.3f}x` the parent.
- The minimum single training row is descriptive Monte Carlo output, not a
  checkpoint evaluation or an independent estimate. For HiddenProjection,
  step {summaries['hidden']['best_single_row_step']} has
  E/N={summaries['hidden']['best_single_row_energy_per_site']:.6f}, but its
  within-step local-energy SD is
  {summaries['hidden']['best_single_row_energy_std_per_site']:.6f}/site and its
  gradient norm is {summaries['hidden']['best_single_row_gradient_global_norm']:.3f}.
  This high-variance row also drives the minimum trailing 10-step mean, so
  neither minimum is used to choose the variant.

These observations do not establish improvement or degradation in expected
performance. There is only one independent seed per model, and the 500 rows are
correlated optimizer states rather than 500 replicates.

## Claim Candidates

- Claim: Under this exact one-seed finite-budget protocol, adding hidden-state
  projections changed the last-10 training energy by `{delta:+.10f}/site`
  relative to the matched parent.
  - Source evidence: two complete 500-row CSV files and Figure 3.
  - Allowed wording: descriptive matched-seed training result.
  - Forbidden stronger wording: statistically significant improvement,
    statistically significant degradation, or a general expressivity claim.
  - Uncertainty: one seed, correlated training rows, stochastic local-energy
    estimates, and no independent post-checkpoint evaluation.
  - Next check: matched multi-seed runs followed by fixed-checkpoint evaluation
    using fresh samples.
  - Decision: keep only as a finite-budget ablation result.
"""
    )
    (output / "stats-appendix.md").write_text(
        f"""# Statistical appendix

- Independent seeds per model: 1.
- Sequential rows per model: {hidden_protocol['steps']} correlated optimizer states.
- Monte Carlo samples per update: {hidden_protocol['samples_per_step']}.
- Primary metric: last-10 mean training energy/site; lower is better.
- HiddenProjection minus parent primary difference: `{delta:+.10f}/site`.
- Figure 1 ribbon: within-step local-energy SEM, not between-seed uncertainty.
- Rows filtered, removed, or downsampled: none.
- Protocol and source hash validation: passed.
- Finite-value and monotonic-timing validation: passed.
- Inferential tests: not performed because n=1 independent seed per model.
- Between-seed standard deviation, confidence interval, p-value, and effect
  size: not identifiable from this design.
- The reported last-50 across-step SD is descriptive optimizer-trajectory
  fluctuation and must not be interpreted as run-to-run uncertainty.
- HiddenProjection step {summaries['hidden']['best_single_row_step']} combines
  E/N={summaries['hidden']['best_single_row_energy_per_site']:.6f} with a
  within-step local-energy SD of
  {summaries['hidden']['best_single_row_energy_std_per_site']:.6f}/site and is
  treated as a noisy training row rather than a validated minimum.
- Independent post-checkpoint evaluation: not performed.
"""
    )
    (output / "figure-catalog.md").write_text(
        f"""# Figure catalog

## Figure 1: HiddenProjection energy versus training step

- Files: `figures/figure-01-hidden-projection-energy-vs-step.pdf`, `.svg`, `.png`.
- Purpose: record the full requested energy-per-site trajectory by step.
- Data: all 500 HiddenProjection rows; no filtering or downsampling.
- Caption requirements: energy is sampled before each update; 100 samples per
  step; the strong line is a trailing 10-step mean; the ribbon is within-step
  Monte Carlo SEM and not seed uncertainty.
- Observation: final E/N={summaries['hidden']['final_energy_per_site']:.6f};
  last-10 mean E/N={summaries['hidden']['last_10_mean_energy_per_site']:.6f};
  the isolated low row at step {summaries['hidden']['best_single_row_step']} has
  within-step SD={summaries['hidden']['best_single_row_energy_std_per_site']:.6f}/site.
- Interpretation: one-seed optimization behavior only.
- Implication: supplies the complete finite-budget trajectory for replication.

## Figure 2: HiddenProjection energy versus cumulative training time

- Files: `figures/figure-02-hidden-projection-energy-vs-time.pdf`, `.svg`, `.png`.
- Purpose: show how energy changed against actual recorded compute time.
- Data: all 500 HiddenProjection rows, including first-step tracing time.
- Caption requirements: cumulative time starts with the traced first update and
  excludes pre-training setup; the strong line is a trailing 10-step mean.
- Observation: recorded training time={summaries['hidden']['training_seconds']:.3f} s;
  first traced step={summaries['hidden']['first_step_seconds']:.3f} s.
- Interpretation: the initial time gap is compilation/tracing, not 93 seconds
  of steady-state optimization.
- Implication: separates time-to-first-update from recurring update cost.

## Figure 3: Parent versus HiddenProjection energy

- Files: `figures/figure-03-parent-vs-hidden-projection-energy.pdf`, `.svg`, `.png`.
- Purpose: compare the isolated hidden projection with its matched parent by
  both training step and cumulative time.
- Data: every training row from both seed-101 runs.
- Caption requirements: emphasize identical protocols, trailing 10-step means,
  different run dates, and the one-seed limitation.
- Observation: HiddenProjection minus parent last-10 E/N={delta:+.6f}.
- Interpretation: descriptive ablation only; no inferential winner is supported.
- Implication: does not justify promotion without matched multi-seed evidence.

## Figure 4: Training-time comparison

- Files: `figures/figure-04-training-time-comparison.pdf`, `.svg`, `.png`.
- Purpose: record first-step tracing, recurring update time, and total training
  cost for the matched GPU runs.
- Data: synchronized per-step times from both complete runs.
- Caption requirements: identify the logarithmic step-time panel, total-time
  bars, RTX 4090 D GPU model, and runs performed on different dates.
- Observation: total-time ratio={time_ratio:.3f}x; post-trace mean-step ratio={later_ratio:.3f}x.
- Interpretation: implementation-cost evidence for this environment only.
- Implication: quantifies the compute budget for a multi-seed replication.
"""
    )
    print(json.dumps({"summaries": summaries, "comparison": comparison}, indent=2))


if __name__ == "__main__":
    main()
