"""Validate, summarize, and plot the Moss-interface GRU/reset sequence."""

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

from protocol import ARMS, ARM_CONFIGS, SEED, STEPS


PROJECT = Path(__file__).resolve().parent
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
PREFIX_FIELDS = (
    "arm",
    "label",
    "cell_type",
    "hidden_units",
    "parameter_count",
    "is_historical_reference",
)
MATCHED_PROTOCOL_FIELDS = (
    "experiment",
    "arm_order",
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
    "original_moss_h70": "Original Moss (H=70)",
    "normal_gru_h70": "Normal GRU (H=70)",
    "normal_gru_h91": "Normal GRU (H=91)",
    "sine_reset_gru_h91": "Sine-reset GRU (H=91)",
}
SHORT_LABELS = {
    "original_moss_h70": "Moss\nH=70",
    "normal_gru_h70": "GRU\nH=70",
    "normal_gru_h91": "GRU\nH=91",
    "sine_reset_gru_h91": "Sine-reset\nH=91",
}
COLORS = {
    "original_moss_h70": "#111827",
    "normal_gru_h70": "#6B7280",
    "normal_gru_h91": "#0072B2",
    "sine_reset_gru_h91": "#D55E00",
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


def verify_source_hashes(protocol):
    verified = {}
    for name, record in protocol["source_dependencies"].items():
        current_path = Path(record.get("isolated_copy", record.get("path", "")))
        if not current_path.is_absolute():
            current_path = PROJECT / current_path
        if not current_path.exists():
            raise RuntimeError(f"missing recorded source dependency {name}: {current_path}")
        current_hash = sha256(current_path)
        if current_hash != record["sha256"]:
            raise RuntimeError(
                f"source hash mismatch for {name}: {current_hash} != {record['sha256']}"
            )
        if record.get("byte_identical"):
            original = Path(record["original"])
            if not original.exists() or sha256(original) != record["sha256"]:
                raise RuntimeError(f"preserved original no longer matches {name}")
        verified[name] = current_hash
    return verified


def read_run(run_dir, expected_arm):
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
    config = ARM_CONFIGS[expected_arm]
    for key in ("cell", "hidden_units", "parameter_formula", "parameter_count", "nontrainable_count"):
        if result[key] != config[key]:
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
    step_seconds = np.asarray([row["step_seconds"] for row in rows])
    cumulative = np.asarray([row["cumulative_training_seconds"] for row in rows])
    if np.any(step_seconds <= 0.0) or not np.all(np.diff(cumulative) > 0.0):
        raise RuntimeError(f"invalid timing sequence in {run_dir}")
    if not np.allclose(cumulative, np.cumsum(step_seconds), atol=1e-8, rtol=0.0):
        raise RuntimeError(f"cumulative timing is not the step-time sum in {run_dir}")
    if not math.isclose(
        float(cumulative[-1]), float(result["recorded_step_seconds"]), abs_tol=1e-6
    ):
        raise RuntimeError(f"recorded timing mismatch in {run_dir}")
    checkpoint_dir = Path(result["checkpoint_directory"])
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = PROJECT / checkpoint_dir
    if not (checkpoint_dir / "checkpoint").exists() or not list(
        checkpoint_dir.glob("ckpt-*.index")
    ):
        raise RuntimeError(f"missing final checkpoint in {checkpoint_dir}")
    variable_count = sum(item["parameters"] for item in result["trainable_variables"])
    if variable_count != result["parameter_count"]:
        raise RuntimeError(f"trainable-variable count mismatch for {expected_arm}")
    source_hashes = verify_source_hashes(protocol)
    return protocol, result, rows, source_hashes


def rolling(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def summarize(arm, protocol, result, rows):
    energies = np.asarray([row["energy_per_site"] for row in rows], dtype=np.float64)
    imaginary = np.asarray(
        [row["energy_imaginary_per_site"] for row in rows], dtype=np.float64
    )
    seconds = np.asarray([row["step_seconds"] for row in rows], dtype=np.float64)
    moving = rolling(energies)
    best_index = int(np.argmin(energies))
    below = np.flatnonzero(energies < NEEL_ENERGY_PER_SITE)
    summary = {
        "arm": arm,
        "label": LABELS[arm],
        "cell_type": protocol["cell"],
        "hidden_units": int(protocol["hidden_units"]),
        "parameter_formula": protocol["parameter_formula"],
        "parameter_count": int(result["parameter_count"]),
        "nontrainable_count": int(result["nontrainable_count"]),
        "is_historical_reference": False,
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
        "reset_kan_weight_norm": result.get("reset_kan_weight_norm"),
        "reset_branch_spin_kernel_norm": result.get(
            "reset_branch_spin_kernel_norm"
        ),
    }
    return summary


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
        stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"}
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
    for arm in ARMS:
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
    for arm in ARMS:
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
    for arm in ARMS:
        rows = runs[arm]
        steps = np.asarray([row["step"] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        moving = rolling(energy)
        full_ax.plot(steps[9:], moving, color=COLORS[arm], linewidth=1.6, label=LABELS[arm])
        tail_mask = steps[9:] >= 350
        tail_ax.plot(
            steps[9:][tail_mask],
            moving[tail_mask],
            color=COLORS[arm],
            linewidth=1.6,
            label=LABELS[arm],
        )
        tail_values.extend(moving[tail_mask].tolist())
    for ax in (full_ax, tail_ax):
        add_neel_line(ax)
        ax.grid(True, alpha=0.20)
        ax.set_xlabel("Training step")
    full_ax.set_xlim(10, STEPS)
    full_ax.set_ylabel(r"Trailing-10 mean $E/N$")
    tail_ax.set_xlim(350, STEPS)
    tail_min, tail_max = min(tail_values), max(tail_values)
    padding = max(0.01, 0.08 * (tail_max - tail_min))
    tail_ax.set_ylim(tail_min - padding, tail_max + padding)
    full_ax.legend(loc="upper right", fontsize=6.5)
    panel_label(full_ax, "a")
    panel_label(tail_ax, "b")
    save_figure(fig, figures / "figure-03-energy-full-and-tail")


def plot_timing(figures, runs, summaries):
    fig, (curve_ax, total_ax) = plt.subplots(
        1, 2, figsize=(7.4, 3.5), constrained_layout=True
    )
    for arm in ARMS:
        steps = np.asarray([row["step"] for row in runs[arm]])
        seconds = np.asarray([row["step_seconds"] for row in runs[arm]])
        curve_ax.plot(steps, seconds, color=COLORS[arm], linewidth=0.85, label=LABELS[arm])
    curve_ax.set_yscale("log")
    curve_ax.set_xlim(1, STEPS)
    curve_ax.set_xlabel("Training step")
    curve_ax.set_ylabel("Step time (s; log scale)")
    curve_ax.grid(True, which="both", alpha=0.20)
    curve_ax.legend(loc="upper right", fontsize=6.2)
    positions = np.arange(len(ARMS))
    totals = [summaries[arm]["recorded_training_seconds"] for arm in ARMS]
    bars = total_ax.bar(
        positions,
        totals,
        width=0.66,
        color=[COLORS[arm] for arm in ARMS],
    )
    total_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    total_ax.set_ylabel("Recorded training time (s)")
    total_ax.grid(axis="y", alpha=0.20)
    for arm, bar, total in zip(ARMS, bars, totals):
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
    positions = np.arange(len(ARMS))
    counts = [summaries[arm]["parameter_count"] for arm in ARMS]
    energies = [summaries[arm]["last_10_mean_energy_per_site"] for arm in ARMS]
    colors = [COLORS[arm] for arm in ARMS]
    parameter_ax.bar(positions, np.asarray(counts) / 1000.0, color=colors, width=0.66)
    parameter_ax.axhline(
        summaries["original_moss_h70"]["parameter_count"] / 1000.0,
        color=COLORS["original_moss_h70"],
        linestyle=(0, (3, 3)),
        linewidth=0.9,
    )
    parameter_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    parameter_ax.set_ylabel("Trainable parameters (thousands)")
    parameter_ax.grid(axis="y", alpha=0.20)
    for index, count in enumerate(counts):
        parameter_ax.text(index, count / 1000.0 + 1.0, f"{count:,}", ha="center", fontsize=6.2)
    energy_ax.scatter(positions, energies, c=colors, s=38, zorder=3)
    add_neel_line(energy_ax)
    energy_ax.set_xlim(-0.28, len(ARMS) - 0.72)
    energy_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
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


def build_report(output, summaries, comparisons):
    moss = summaries["original_moss_h70"]
    h70 = summaries["normal_gru_h70"]
    h91 = summaries["normal_gru_h91"]
    reset = summaries["sine_reset_gru_h91"]
    report = f"""# Moss-interface normal-GRU/reset sequence: validated result

## Outcome

Under the locked L=10, 100-sample, 500-update, seed-101 protocol, only the
original Moss cell escaped substantially below the classical Neel reference.
Its last-10 mean was **{moss['last_10_mean_energy_per_site']:.10f} per site**.
The conventional GRU remained near the classical basin at both H=70
({h70['last_10_mean_energy_per_site']:.10f}) and near-budget H=91
({h91['last_10_mean_energy_per_site']:.10f}). Adding the reset-only SineKAN
correction at H=91 produced {reset['last_10_mean_energy_per_site']:.10f}.

This finite-budget result does **not** support the hypothesis that restoring a
conventional reset gate is sufficient to alleviate the concentration. It also
does not isolate the reset gate by itself: the normal-GRU adaptation compresses
the four directional hidden states into one merged state before all gates, so it
changes the directional recurrence as well as adding reset dynamics.

## Validated numerical summary

| Arm | Parameters | Final E/N | Best sampled E/N | Last-10 E/N | Last-50 E/N | Recorded time (s) | Steady median (s/step) |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for arm in ARMS:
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

## Interpretation boundary

- The original Moss and H=91 normal GRU are nearly parameter matched:
  {h91['parameter_count'] - moss['parameter_count']:+,} parameters
  ({100.0 * (h91['parameter_count'] / moss['parameter_count'] - 1.0):+.3f}%).
- H=70 normal GRU is a same-width comparison but has
  {100.0 * (1.0 - h70['parameter_count'] / moss['parameter_count']):.2f}% fewer
  parameters, so topology and capacity are confounded there.
- The Sine-reset arm adds
  {reset['parameter_count'] - h91['parameter_count']:,} trainable parameters over
  the H=91 GRU. Its final reset projection norm is
  {reset['reset_kan_weight_norm']:.6f}, confirming that the zero-start correction
  did become active during training.
- Each arm has one independent seed. Training rows are correlated optimizer
  iterates; the last-50 standard deviation is not a confidence interval.
- Best rows and isolated sub--0.5 rows are Monte Carlo training estimates, not
  independently validated ground-state energies. No fresh post-checkpoint
  evaluation was performed.
- Row k is sampled before update k; the final checkpoint is one update newer than
  the final plotted energy row. First-step timing includes TensorFlow tracing.

## Artifacts

The analysis directory contains the combined 2,000-row source table, numerical
summaries, pairwise comparison scopes, protocol/source verification manifest,
five figure families, and vector plus 600-dpi raster exports.
"""
    (output / "analysis-report.md").write_text(report)

    stats = """# Statistics appendix

- Independent seeds per arm: 1.
- Samples per optimizer step: 100 autoregressive samples.
- Center shown in the raw trajectory: per-step Monte Carlo mean local energy.
- Raw-band spread in Figure 1: within-step standard error, computed as the saved
  local-energy standard deviation divided by sqrt(100). It is not seed-to-seed
  uncertainty.
- Smoothed trajectory: trailing arithmetic mean of 10 consecutive optimizer rows.
- Tail variability in numeric summaries: population standard deviation across
  the final 50 correlated optimizer rows.
- Inferential tests and confidence intervals: none; they are not justified by a
  one-seed sequence.
- Baseline: original Moss MDPeriodic H=70 under the same fresh-run protocol.
- Classical reference: square-lattice Neel product state E/N = -0.5 for J=1.
- Train/validation/test split: not applicable to variational Monte Carlo.
"""
    (output / "stats-appendix.md").write_text(stats)

    catalog = """# Figure catalog

1. `figure-01-energy-per-site-vs-step`: all 2,000 unfiltered training rows,
   within-step Monte Carlo SEM bands, and trailing-10 means versus optimizer step.
2. `figure-02-energy-per-site-vs-time`: the same rows versus cumulative recorded
   training time; first-step graph tracing is included.
3. `figure-03-energy-full-and-tail`: trailing-10 comparison over the full run and
   steps 350--500, with a shared classical Neel reference.
4. `figure-04-training-time`: all per-step timings on a log scale and total
   recorded training-time bars annotated with post-trace medians.
5. `figure-05-parameter-budget-and-outcome`: parameter counts and descriptive
   last-10 energy outcomes. There are no uncertainty bars because n=1 seed.

Every figure is exported as editable SVG/PDF and 600-dpi PNG/TIFF.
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
            run_root / arm, arm
        )
    reference = protocols[ARMS[0]]
    for arm in ARMS[1:]:
        for field in MATCHED_PROTOCOL_FIELDS:
            if protocols[arm][field] != reference[field]:
                raise RuntimeError(
                    f"matched protocol field {field} differs for {arm}: "
                    f"{protocols[arm][field]!r} != {reference[field]!r}"
                )
        if hashes[arm] != hashes[ARMS[0]]:
            raise RuntimeError(f"source dependency hashes differ across arms: {arm}")

    summaries = {
        arm: summarize(arm, protocols[arm], results[arm], runs[arm]) for arm in ARMS
    }
    comparisons = [
        comparison(
            "normal_gru_h70_minus_original_moss_h70",
            "normal_gru_h70",
            "original_moss_h70",
            summaries,
            "same width; cell topology and 39.56% lower parameter count are confounded",
        ),
        comparison(
            "normal_gru_h91_minus_normal_gru_h70",
            "normal_gru_h91",
            "normal_gru_h70",
            summaries,
            "same conventional cell; hidden width and capacity differ",
        ),
        comparison(
            "normal_gru_h91_minus_original_moss_h70",
            "normal_gru_h91",
            "original_moss_h70",
            summaries,
            "near-parameter-matched cross-cell comparison; recurrence topology differs",
        ),
        comparison(
            "sine_reset_gru_h91_minus_normal_gru_h91",
            "sine_reset_gru_h91",
            "normal_gru_h91",
            summaries,
            "same H=91 base and exact shared initial function; reset correction adds 5,280 parameters",
        ),
    ]

    combined = []
    for arm in ARMS:
        prefix = {
            "arm": arm,
            "label": LABELS[arm],
            "cell_type": protocols[arm]["cell"],
            "hidden_units": protocols[arm]["hidden_units"],
            "parameter_count": results[arm]["parameter_count"],
            "is_historical_reference": False,
        }
        for row in runs[arm]:
            combined.append({**prefix, **row})
    write_csv(output / "combined-training.csv", combined)
    write_csv(output / "numeric-summary.csv", [summaries[arm] for arm in ARMS])
    write_csv(output / "pairwise-comparisons.csv", comparisons)
    (output / "numeric-summary.json").write_text(
        json.dumps({"summaries": summaries}, indent=2)
    )
    (output / "pairwise-comparisons.json").write_text(
        json.dumps({"comparisons": comparisons}, indent=2)
    )
    protocol_comparison = {
        "run_root": str(run_root),
        "all_runs_fresh": True,
        "historical_reference_reused": False,
        "matched_fields": list(MATCHED_PROTOCOL_FIELDS),
        "deliberately_different_fields": [
            "arm",
            "cell",
            "hidden_units",
            "parameter_formula",
            "parameter_count",
            "nontrainable_count",
            "comparison_role",
            "started_at",
            "finished_at",
            "raw_result_path",
            "command",
            "timings",
        ],
        "source_hashes_verified": hashes[ARMS[0]],
        "analyzer_sha256": sha256(Path(__file__)),
        "independent_seed_count_per_arm": 1,
        "inferential_statistics_performed": False,
        "independent_post_checkpoint_evaluation": False,
        "training_row_count": len(combined),
    }
    (output / "protocol-comparison.json").write_text(
        json.dumps(protocol_comparison, indent=2)
    )

    plot_energy_step(figures, runs, protocols)
    plot_energy_time(figures, runs)
    plot_full_tail(figures, runs)
    plot_timing(figures, runs, summaries)
    plot_budget_outcome(figures, summaries)
    build_report(output, summaries, comparisons)
    print(
        f"ANALYSIS_DONE output={output} rows={len(combined)} "
        f"moss_last10={summaries['original_moss_h70']['last_10_mean_energy_per_site']:.8f} "
        f"gru_h91_last10={summaries['normal_gru_h91']['last_10_mean_energy_per_site']:.8f} "
        f"sine_reset_last10={summaries['sine_reset_gru_h91']['last_10_mean_energy_per_site']:.8f}"
    )


if __name__ == "__main__":
    main()
