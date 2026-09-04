"""Validate, summarize, and plot the direct-directional GRU tests."""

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

from protocol import ARMS, ARM_CONFIGS, STEPS


PROJECT = Path(__file__).resolve().parent
PREVIOUS_PROJECT = (
    PROJECT.parent
    / "NormalGRUResetSequence_L10_S100_T500_LR5e4_Seed101_GPU_20260902"
)
PREVIOUS_RUN_ROOT = (
    PREVIOUS_PROJECT
    / "results/moss_normal_gru_reset_sequence_l10_seed101_gpu1_20260902"
)
MOSS_ARM = "original_moss_h70"
MERGE_ARM = "normal_gru_h70"
PRIMARY_MODELS = (MOSS_ARM,) + ARMS
ALL_MODELS = PRIMARY_MODELS + (MERGE_ARM,)
REFERENCE_CONFIGS = {
    MOSS_ARM: {
        "cell": "MDPeriodic",
        "hidden_units": 70,
        "parameter_formula": "12*H^2+22*H+4",
        "parameter_count": 60_344,
        "nontrainable_count": 0,
    },
    MERGE_ARM: {
        "cell": "MDStandardGRU",
        "hidden_units": 70,
        "parameter_formula": "7*H^2+31*H+4",
        "parameter_count": 36_474,
        "nontrainable_count": 0,
    },
}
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
MATCHED_PROTOCOL_FIELDS = (
    "preserved_interface",
    "lattice_size_x",
    "lattice_size_y",
    "num_spins",
    "boundary_condition",
    "hamiltonian",
    "coupling_j",
    "num_bonds",
    "samples_per_step",
    "steps",
    "learning_rate",
    "learning_rate_schedule",
    "optimizer",
    "gradient_clip",
    "seed_count",
    "seed",
    "use_complex",
    "apply_marshall_sign",
    "h_symmetries_u1",
    "l_symmetries_c4v",
    "spin_parity",
    "annealing",
    "temperature",
    "probability_clip",
    "local_energy_batching",
    "connected_configurations_per_step",
    "energy_row_semantics",
    "independent_post_checkpoint_evaluation",
    "python_version",
    "tensorflow_version",
    "tf_use_legacy_keras",
    "source_repo_git_head",
    "cuda_visible_devices",
    "gpu_details",
)
LABELS = {
    MOSS_ARM: "Original Moss (H=70)",
    "direct_gru_h70": "Direct GRU (H=70)",
    "direct_gru_h60": "Direct GRU (H=60)",
    MERGE_ARM: "Merge-first GRU (H=70)",
}
SHORT_LABELS = {
    MOSS_ARM: "Moss\nH=70",
    "direct_gru_h70": "Direct\nH=70",
    "direct_gru_h60": "Direct\nH=60",
    MERGE_ARM: "Merge-first\nH=70",
}
COLORS = {
    MOSS_ARM: "#111827",
    "direct_gru_h70": "#D55E00",
    "direct_gru_h60": "#0072B2",
    MERGE_ARM: "#6B7280",
}
NEEL_ENERGY_PER_SITE = -0.5


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def configure_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_source_hashes(protocol, project_root):
    verified = {}
    for name, record in protocol["source_dependencies"].items():
        current_path = Path(record.get("isolated_copy", record.get("path", "")))
        if not current_path.is_absolute():
            current_path = project_root / current_path
        if not current_path.exists():
            raise RuntimeError(f"missing recorded source dependency {name}: {current_path}")
        current_hash = sha256(current_path)
        if current_hash != record["sha256"]:
            raise RuntimeError(f"source hash mismatch for {name}")
        if record.get("byte_identical"):
            original = Path(record["original"])
            if not original.exists() or sha256(original) != record["sha256"]:
                raise RuntimeError(f"preserved original no longer matches {name}")
        verified[name] = current_hash
    return verified


def read_run(run_dir, expected_arm, expected_config, project_root):
    protocol_path = run_dir / "protocol.json"
    result_path = run_dir / "result.json"
    training_path = run_dir / "training.csv"
    for path in (protocol_path, result_path, training_path):
        if not path.exists():
            raise RuntimeError(f"missing completed-run artifact: {path}")
    protocol = json.loads(protocol_path.read_text())
    result = json.loads(result_path.read_text())
    if protocol["arm"] != expected_arm or result["arm"] != expected_arm:
        raise RuntimeError(f"arm identity mismatch in {run_dir}")
    for key, value in protocol.items():
        if result.get(key) != value:
            raise RuntimeError(f"protocol/result mismatch for {key} in {run_dir}")
    for key in (
        "cell",
        "hidden_units",
        "parameter_formula",
        "parameter_count",
        "nontrainable_count",
    ):
        if result[key] != expected_config[key]:
            raise RuntimeError(f"unexpected {key} for {expected_arm}")
    with training_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise RuntimeError(f"unexpected columns in {training_path}")
        rows = []
        for raw in reader:
            row = {field: float(raw[field]) for field in FIELDS}
            row["step"] = int(row["step"])
            rows.append(row)
    expected_steps = int(protocol["steps"])
    if len(rows) != expected_steps or result["training_rows"] != expected_steps:
        raise RuntimeError(f"expected {expected_steps} rows in {run_dir}")
    if [row["step"] for row in rows] != list(range(1, expected_steps + 1)):
        raise RuntimeError(f"incomplete step sequence in {run_dir}")
    values = np.asarray([[row[field] for field in FIELDS[1:]] for row in rows])
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"non-finite training value in {run_dir}")
    seconds = np.asarray([row["step_seconds"] for row in rows])
    cumulative = np.asarray([row["cumulative_training_seconds"] for row in rows])
    if np.any(seconds <= 0.0) or not np.all(np.diff(cumulative) > 0.0):
        raise RuntimeError(f"invalid timing sequence in {run_dir}")
    if not np.allclose(cumulative, np.cumsum(seconds), atol=1e-8, rtol=0.0):
        raise RuntimeError(f"cumulative timing mismatch in {run_dir}")
    if not math.isclose(cumulative[-1], result["recorded_step_seconds"], abs_tol=1e-6):
        raise RuntimeError(f"recorded timing mismatch in {run_dir}")
    checkpoint_dir = Path(result["checkpoint_directory"])
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = project_root / checkpoint_dir
    if not (checkpoint_dir / "checkpoint").exists() or not list(
        checkpoint_dir.glob("ckpt-*.index")
    ):
        raise RuntimeError(f"missing final checkpoint in {checkpoint_dir}")
    if sum(item["parameters"] for item in result["trainable_variables"]) != result[
        "parameter_count"
    ]:
        raise RuntimeError(f"trainable-variable count mismatch for {expected_arm}")
    hashes = verify_source_hashes(protocol, project_root)
    return protocol, result, rows, hashes


def rolling(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def summarize(arm, protocol, result, rows, reused_comparator=False):
    energies = np.asarray([row["energy_per_site"] for row in rows], dtype=np.float64)
    imaginary = np.asarray(
        [row["energy_imaginary_per_site"] for row in rows], dtype=np.float64
    )
    seconds = np.asarray([row["step_seconds"] for row in rows], dtype=np.float64)
    moving = rolling(energies)
    best_index = int(np.argmin(energies))
    below = np.flatnonzero(energies < NEEL_ENERGY_PER_SITE)
    return {
        "arm": arm,
        "label": LABELS[arm],
        "cell_type": protocol["cell"],
        "hidden_units": int(protocol["hidden_units"]),
        "parameter_formula": protocol["parameter_formula"],
        "parameter_count": int(result["parameter_count"]),
        "nontrainable_count": int(result["nontrainable_count"]),
        "reused_fresh_comparator": reused_comparator,
        "seed": int(protocol["seed"]),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_single_row_energy_per_site": float(energies[best_index]),
        "best_single_row_step": best_index + 1,
        "best_10_step_mean_energy_per_site": float(np.min(moving)),
        "best_10_step_mean_end_step": int(np.argmin(moving) + 10),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "last_50_sd_across_correlated_steps": float(np.std(energies[-50:], ddof=0)),
        "last_10_minus_neel_energy_per_site": float(
            np.mean(energies[-10:]) - NEEL_ENERGY_PER_SITE
        ),
        "first_single_row_below_neel_step": int(below[0] + 1) if len(below) else None,
        "last_50_fraction_below_neel": float(np.mean(energies[-50:] < NEEL_ENERGY_PER_SITE)),
        "max_abs_imaginary_energy_per_site": float(np.max(np.abs(imaginary))),
        "recorded_training_seconds": float(result["recorded_step_seconds"]),
        "train_call_wall_seconds": float(result["train_call_wall_seconds"]),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
    }


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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


def add_neel_line(ax, label=False):
    ax.axhline(
        NEEL_ENERGY_PER_SITE,
        color="#8B1E3F",
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        alpha=0.85,
        label=r"Classical Néel, $E/N=-0.5$" if label else None,
        zorder=0,
    )


def panel_label(ax, label):
    ax.text(
        0.01,
        0.98,
        label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        va="top",
        ha="left",
    )


def plot_energy_step(figures, runs, protocols):
    fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
    for arm in PRIMARY_MODELS:
        rows = runs[arm]
        steps = np.asarray([row["step"] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        sem = np.asarray([row["energy_std_per_site"] for row in rows]) / math.sqrt(
            int(protocols[arm]["samples_per_step"])
        )
        ax.fill_between(
            steps,
            energy - sem,
            energy + sem,
            color=COLORS[arm],
            alpha=0.035,
            linewidth=0,
        )
        ax.plot(steps, energy, color=COLORS[arm], alpha=0.10, linewidth=0.55)
        ax.plot(
            steps[9:],
            rolling(energy),
            color=COLORS[arm],
            linewidth=1.8,
            label=LABELS[arm],
        )
    add_neel_line(ax, label=True)
    ax.set_xlim(1, STEPS)
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel(r"Energy per site, $E/N$")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="upper right", ncol=2)
    save_figure(fig, figures / "figure-01-energy-per-site-vs-step")


def plot_energy_time(figures, runs):
    fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
    for arm in PRIMARY_MODELS:
        rows = runs[arm]
        time_values = np.asarray([row["cumulative_training_seconds"] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        ax.plot(time_values, energy, color=COLORS[arm], alpha=0.10, linewidth=0.55)
        ax.plot(
            time_values[9:],
            rolling(energy),
            color=COLORS[arm],
            linewidth=1.8,
            label=LABELS[arm],
        )
    add_neel_line(ax, label=True)
    ax.set_xlim(left=0.0)
    ax.set_xlabel("Cumulative recorded training time (s; tracing included)")
    ax.set_ylabel(r"Energy per site, $E/N$")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="upper right", ncol=2)
    save_figure(fig, figures / "figure-02-energy-per-site-vs-time")


def plot_full_tail(figures, runs):
    fig, (full_ax, tail_ax) = plt.subplots(
        1, 2, figsize=(7.4, 3.5), constrained_layout=True
    )
    tail_values = [NEEL_ENERGY_PER_SITE]
    for arm in PRIMARY_MODELS:
        rows = runs[arm]
        steps = np.asarray([row["step"] for row in rows])
        moving = rolling(np.asarray([row["energy_per_site"] for row in rows]))
        full_ax.plot(
            steps[9:], moving, color=COLORS[arm], linewidth=1.6, label=LABELS[arm]
        )
        tail_mask = steps[9:] >= 350
        tail_ax.plot(
            steps[9:][tail_mask],
            moving[tail_mask],
            color=COLORS[arm],
            linewidth=1.6,
        )
        tail_values.extend(moving[tail_mask].tolist())
    for ax in (full_ax, tail_ax):
        add_neel_line(ax)
        ax.grid(True, alpha=0.20)
        ax.set_xlabel("Training step")
    full_ax.set_xlim(10, STEPS)
    full_ax.set_ylabel(r"Trailing-10 mean $E/N$")
    full_ax.legend(loc="upper right", fontsize=6.5)
    tail_ax.set_xlim(350, STEPS)
    span = max(tail_values) - min(tail_values)
    padding = max(0.01, 0.08 * span)
    tail_ax.set_ylim(min(tail_values) - padding, max(tail_values) + padding)
    panel_label(full_ax, "a")
    panel_label(tail_ax, "b")
    save_figure(fig, figures / "figure-03-energy-full-and-tail")


def plot_timing(figures, runs, summaries):
    fig, (curve_ax, total_ax) = plt.subplots(
        1, 2, figsize=(7.4, 3.5), constrained_layout=True
    )
    for arm in PRIMARY_MODELS:
        steps = np.asarray([row["step"] for row in runs[arm]])
        seconds = np.asarray([row["step_seconds"] for row in runs[arm]])
        curve_ax.plot(steps, seconds, color=COLORS[arm], linewidth=0.85, label=LABELS[arm])
    curve_ax.set_yscale("log")
    curve_ax.set_xlim(1, STEPS)
    curve_ax.set_xlabel("Training step")
    curve_ax.set_ylabel("Step time (s; log scale)")
    curve_ax.grid(True, which="both", alpha=0.20)
    curve_ax.legend(loc="upper right", fontsize=6.4)
    positions = np.arange(len(PRIMARY_MODELS))
    totals = [summaries[arm]["recorded_training_seconds"] for arm in PRIMARY_MODELS]
    bars = total_ax.bar(
        positions,
        totals,
        width=0.66,
        color=[COLORS[arm] for arm in PRIMARY_MODELS],
    )
    total_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in PRIMARY_MODELS])
    total_ax.set_ylabel("Recorded training time (s)")
    total_ax.grid(axis="y", alpha=0.20)
    for arm, bar, total in zip(PRIMARY_MODELS, bars, totals):
        median = summaries[arm]["post_trace_median_step_seconds"]
        total_ax.text(
            bar.get_x() + bar.get_width() / 2,
            total,
            f"{total:.1f}s\n({median:.3f}s/step)",
            ha="center",
            va="bottom",
            fontsize=6.2,
        )
    total_ax.set_ylim(top=max(totals) * 1.19)
    panel_label(curve_ax, "a")
    panel_label(total_ax, "b")
    save_figure(fig, figures / "figure-04-training-time")


def plot_budget_outcome(figures, summaries):
    fig, (parameter_ax, energy_ax) = plt.subplots(
        1, 2, figsize=(7.4, 3.5), constrained_layout=True
    )
    positions = np.arange(len(PRIMARY_MODELS))
    counts = [summaries[arm]["parameter_count"] for arm in PRIMARY_MODELS]
    energies = [summaries[arm]["last_10_mean_energy_per_site"] for arm in PRIMARY_MODELS]
    colors = [COLORS[arm] for arm in PRIMARY_MODELS]
    parameter_ax.bar(positions, np.asarray(counts) / 1000.0, color=colors, width=0.66)
    parameter_ax.axhline(
        summaries[MOSS_ARM]["parameter_count"] / 1000.0,
        color=COLORS[MOSS_ARM],
        linestyle=(0, (3, 3)),
        linewidth=0.9,
    )
    parameter_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in PRIMARY_MODELS])
    parameter_ax.set_ylabel("Trainable parameters (thousands)")
    parameter_ax.grid(axis="y", alpha=0.20)
    for index, count in enumerate(counts):
        parameter_ax.text(index, count / 1000.0 + 1.0, f"{count:,}", ha="center", fontsize=6.2)
    energy_ax.scatter(positions, energies, c=colors, s=38, zorder=3)
    add_neel_line(energy_ax)
    energy_ax.set_xlim(-0.28, len(PRIMARY_MODELS) - 0.72)
    energy_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in PRIMARY_MODELS])
    energy_ax.set_ylabel(r"Last-10 mean $E/N$")
    energy_ax.grid(axis="y", alpha=0.20)
    for index, energy in enumerate(energies):
        energy_ax.annotate(
            f"{energy:.4f}",
            (index, energy),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=6.2,
        )
    panel_label(parameter_ax, "a")
    panel_label(energy_ax, "b")
    save_figure(fig, figures / "figure-05-parameter-budget-and-outcome")


def plot_merge_context(figures, runs):
    fig, (full_ax, tail_ax) = plt.subplots(
        1, 2, figsize=(7.4, 3.5), constrained_layout=True
    )
    models = (MOSS_ARM, MERGE_ARM, "direct_gru_h70")
    for arm in models:
        rows = runs[arm]
        steps = np.asarray([row["step"] for row in rows])
        moving = rolling(np.asarray([row["energy_per_site"] for row in rows]))
        full_ax.plot(
            steps[9:], moving, color=COLORS[arm], linewidth=1.6, label=LABELS[arm]
        )
        mask = steps[9:] >= 350
        tail_ax.plot(steps[9:][mask], moving[mask], color=COLORS[arm], linewidth=1.6)
    for ax in (full_ax, tail_ax):
        add_neel_line(ax)
        ax.grid(True, alpha=0.20)
        ax.set_xlabel("Training step")
    full_ax.set_ylabel(r"Trailing-10 mean $E/N$")
    full_ax.legend(loc="upper right", fontsize=6.5)
    tail_ax.set_xlim(350, STEPS)
    tail_ax.set_ylim(-0.515, -0.475)
    panel_label(full_ax, "a")
    panel_label(tail_ax, "b")
    save_figure(fig, figures / "figure-06-direct-vs-merge-first-h70")


def comparison(name, left, right, summaries, scope):
    lhs = summaries[left]
    rhs = summaries[right]
    return {
        "comparison": name,
        "left_arm": left,
        "right_arm": right,
        "parameter_difference_left_minus_right": lhs["parameter_count"] - rhs["parameter_count"],
        "parameter_ratio_left_over_right": lhs["parameter_count"] / rhs["parameter_count"],
        "final_energy_difference_left_minus_right": lhs["final_energy_per_site"] - rhs["final_energy_per_site"],
        "last_10_energy_difference_left_minus_right": lhs["last_10_mean_energy_per_site"] - rhs["last_10_mean_energy_per_site"],
        "last_50_energy_difference_left_minus_right": lhs["last_50_mean_energy_per_site"] - rhs["last_50_mean_energy_per_site"],
        "recorded_training_time_ratio_left_over_right": lhs["recorded_training_seconds"] / rhs["recorded_training_seconds"],
        "post_trace_median_ratio_left_over_right": lhs["post_trace_median_step_seconds"] / rhs["post_trace_median_step_seconds"],
        "comparison_scope": scope,
    }


def build_reports(output, summaries):
    moss = summaries[MOSS_ARM]
    h70 = summaries["direct_gru_h70"]
    h60 = summaries["direct_gru_h60"]
    merge = summaries[MERGE_ARM]
    report = f"""# Direct-directional GRU tests: validated result

## Outcome

Restoring separate direct projections from all four directional states did not
restore finite-budget escape from the classical Neel basin. Under the locked
L=10, 100-sample, 500-update, seed-101 protocol, the direct H70 arm ended with a
last-10 mean of **{h70['last_10_mean_energy_per_site']:.10f} E/N**, and the
near-budget H60 arm ended at **{h60['last_10_mean_energy_per_site']:.10f} E/N**.
The reused fresh Moss H70 control reached
**{moss['last_10_mean_energy_per_site']:.10f} E/N**.

The result rules out the shared merge-first bottleneck as a sufficient
explanation for the earlier conventional-GRU failure in this seed. It does not
show that directional projections are irrelevant: the direct cell still adds a
reset gate, applies it to every directional state before the candidate, and uses
different initialization/tensor organization from Moss.

## Validated numerical summary

| Arm | Parameters | Final E/N | Best sampled E/N | Last-10 E/N | Last-50 E/N | Recorded time (s) | Steady median (s/step) |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for arm in PRIMARY_MODELS:
        item = summaries[arm]
        report += (
            f"| {item['label']} | {item['parameter_count']:,} | "
            f"{item['final_energy_per_site']:.10f} | "
            f"{item['best_single_row_energy_per_site']:.10f} | "
            f"{item['last_10_mean_energy_per_site']:.10f} | "
            f"{item['last_50_mean_energy_per_site']:.10f} | "
            f"{item['recorded_training_seconds']:.3f} | "
            f"{item['post_trace_median_step_seconds']:.4f} |\n"
        )
    report += f"""

## Comparison boundaries

- H70 is hidden-width matched but has
  {h70['parameter_count'] - moss['parameter_count']:+,} parameters
  ({100.0 * (h70['parameter_count'] / moss['parameter_count'] - 1.0):+.2f}%)
  relative to Moss.
- H60 is near-budget matched at
  {h60['parameter_count'] - moss['parameter_count']:+,} parameters
  ({100.0 * (h60['parameter_count'] / moss['parameter_count'] - 1.0):+.2f}%)
  but changes hidden width.
- At equal H70, the direct arm's last-10 mean differs from the prior merge-first
  arm by
  {h70['last_10_mean_energy_per_site'] - merge['last_10_mean_energy_per_site']:+.10f}
  E/N; neither crossed below -0.5 in any saved training row.
- The Moss comparator is the source-verified fresh seed-101 process from the
  immediately preceding experiment, not a new independent replicate.
- Each architecture has one seed. Training rows are correlated optimizer
  iterates; tail standard deviations are not confidence intervals.
- No independent post-checkpoint evaluation was performed. Row k is sampled
  before update k, and first-step timing includes graph tracing.

## Mechanistic implication

The clean next factor is the reset operation itself. An exact Moss-initialized
arm with a neutral, gradually activated reset path would separate reset dynamics
from directional routing and initialization. The current data do not justify
claiming that the reset gate is definitively causal, only that direct routing
did not rescue this reset-bearing cell under the tested budget.
"""
    (output / "analysis-report.md").write_text(report)

    stats = """# Statistics appendix

- Independent seeds per architecture: 1.
- Samples per optimizer step: 100 autoregressive samples.
- Raw trajectory center: per-step Monte Carlo mean local energy.
- Figure 1 bands: within-step local-energy SEM, not seed uncertainty.
- Smoothed trajectory: trailing arithmetic mean of 10 optimizer rows.
- Tail spread: population standard deviation over 50 correlated rows.
- Inferential tests and confidence intervals: none.
- Baseline: source-verified fresh Moss MDPeriodic H70 seed-101 run reused from
  the immediately preceding matched protocol.
- Classical reference: Neel product-state E/N = -0.5 at J=1.
- Train/validation/test split: not applicable to variational Monte Carlo.
"""
    (output / "stats-appendix.md").write_text(stats)

    catalog = """# Figure catalog

1. `figure-01-energy-per-site-vs-step`: all 1,500 primary rows, within-step SEM,
   and trailing-10 means versus optimizer step.
2. `figure-02-energy-per-site-vs-time`: the same rows versus cumulative recorded
   time, including first-step graph tracing.
3. `figure-03-energy-full-and-tail`: full and steps 350--500 trailing-10 views.
4. `figure-04-training-time`: all step times and total recorded-time bars.
5. `figure-05-parameter-budget-and-outcome`: trainable counts and last-10 means.
6. `figure-06-direct-vs-merge-first-h70`: supplemental same-width context using
   the previous merge-first H70 trajectory.

Every figure uses all relevant rows and is exported as editable SVG/PDF plus
600-dpi PNG/TIFF.
"""
    (output / "figure-catalog.md").write_text(catalog)


def main():
    args = parse_args()
    configure_matplotlib()
    run_root = args.run_root.resolve()
    output = (args.output or (run_root / "analysis")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    figures = output / "figures"
    figures.mkdir()

    protocols = {}
    results = {}
    runs = {}
    hashes = {}
    for arm in ARMS:
        protocols[arm], results[arm], runs[arm], hashes[arm] = read_run(
            run_root / arm,
            arm,
            ARM_CONFIGS[arm],
            PROJECT,
        )
    for arm in (MOSS_ARM, MERGE_ARM):
        protocols[arm], results[arm], runs[arm], hashes[arm] = read_run(
            PREVIOUS_RUN_ROOT / arm,
            arm,
            REFERENCE_CONFIGS[arm],
            PREVIOUS_PROJECT,
        )

    reference = protocols[MOSS_ARM]
    for arm in (MERGE_ARM,) + ARMS:
        for field in MATCHED_PROTOCOL_FIELDS:
            if protocols[arm][field] != reference[field]:
                raise RuntimeError(f"matched protocol field {field} differs for {arm}")
    if hashes[ARMS[0]] != hashes[ARMS[1]]:
        raise RuntimeError("new-arm source dependency hashes differ")
    if hashes[MOSS_ARM] != hashes[MERGE_ARM]:
        raise RuntimeError("previous comparator source dependency hashes differ")

    summaries = {
        arm: summarize(
            arm,
            protocols[arm],
            results[arm],
            runs[arm],
            reused_comparator=arm in (MOSS_ARM, MERGE_ARM),
        )
        for arm in ALL_MODELS
    }
    comparisons = [
        comparison(
            "direct_h70_minus_moss_h70",
            "direct_gru_h70",
            MOSS_ARM,
            summaries,
            "same H=70 width; direct GRU has 33.52% more parameters and a reset gate",
        ),
        comparison(
            "direct_h60_minus_moss_h70",
            "direct_gru_h60",
            MOSS_ARM,
            summaries,
            "near parameter budget; hidden width and recurrence differ",
        ),
        comparison(
            "direct_h70_minus_direct_h60",
            "direct_gru_h70",
            "direct_gru_h60",
            summaries,
            "same direct cell; hidden width and capacity differ",
        ),
        comparison(
            "direct_h70_minus_merge_first_h70",
            "direct_gru_h70",
            MERGE_ARM,
            summaries,
            "same H=70 width; routing and parameter count differ",
        ),
    ]

    combined = []
    for arm in PRIMARY_MODELS:
        prefix = {
            "arm": arm,
            "label": LABELS[arm],
            "cell_type": protocols[arm]["cell"],
            "hidden_units": protocols[arm]["hidden_units"],
            "parameter_count": results[arm]["parameter_count"],
            "reused_fresh_comparator": arm == MOSS_ARM,
        }
        combined.extend({**prefix, **row} for row in runs[arm])
    write_csv(output / "combined-training.csv", combined)
    write_csv(output / "numeric-summary.csv", [summaries[arm] for arm in PRIMARY_MODELS])
    write_csv(output / "pairwise-comparisons.csv", comparisons)
    (output / "numeric-summary.json").write_text(
        json.dumps({"summaries": {arm: summaries[arm] for arm in PRIMARY_MODELS}}, indent=2)
    )
    (output / "supplemental-merge-summary.json").write_text(
        json.dumps({MERGE_ARM: summaries[MERGE_ARM]}, indent=2)
    )
    (output / "pairwise-comparisons.json").write_text(
        json.dumps({"comparisons": comparisons}, indent=2)
    )
    protocol_comparison = {
        "new_run_root": str(run_root),
        "moss_comparator_run": str(PREVIOUS_RUN_ROOT / MOSS_ARM),
        "merge_context_run": str(PREVIOUS_RUN_ROOT / MERGE_ARM),
        "new_arms_fresh": True,
        "moss_comparator_reused": True,
        "moss_comparator_provenance": (
            "fresh seed-101 process from immediately preceding matched experiment"
        ),
        "matched_fields": list(MATCHED_PROTOCOL_FIELDS),
        "new_source_hashes_verified": hashes[ARMS[0]],
        "comparator_source_hashes_verified": hashes[MOSS_ARM],
        "analyzer_sha256": sha256(Path(__file__)),
        "independent_seed_count_per_architecture": 1,
        "inferential_statistics_performed": False,
        "independent_post_checkpoint_evaluation": False,
        "primary_training_row_count": len(combined),
    }
    (output / "protocol-comparison.json").write_text(
        json.dumps(protocol_comparison, indent=2)
    )

    plot_energy_step(figures, runs, protocols)
    plot_energy_time(figures, runs)
    plot_full_tail(figures, runs)
    plot_timing(figures, runs, summaries)
    plot_budget_outcome(figures, summaries)
    plot_merge_context(figures, runs)
    build_reports(output, summaries)
    print(
        f"ANALYSIS_DONE output={output} rows={len(combined)} "
        f"moss_last10={summaries[MOSS_ARM]['last_10_mean_energy_per_site']:.8f} "
        f"direct_h70_last10={summaries['direct_gru_h70']['last_10_mean_energy_per_site']:.8f} "
        f"direct_h60_last10={summaries['direct_gru_h60']['last_10_mean_energy_per_site']:.8f}"
    )


if __name__ == "__main__":
    main()
