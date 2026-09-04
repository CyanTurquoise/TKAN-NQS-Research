"""Validate, summarize, and visualize the SineGRU initialization factorial."""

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

from protocol import (
    ARMS,
    ARM_CONFIGS,
    EVALUATION_SAMPLES,
    EXPECTED_PARAMETER_COUNT,
    MOSS_FULL,
    MOSS_HEADS,
    MOSS_RECURRENT,
    NATIVE_NATIVE,
    SEED,
    STEPS,
)


PROJECT = Path(__file__).resolve().parent
NEEL_ENERGY = -0.5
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
MATCHED_FIELDS = (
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
    "probability_clipping",
    "evaluation_seed",
    "evaluation_samples",
    "evaluation_batching",
    "parameter_count",
)
LABELS = {
    NATIVE_NATIVE: "Native recurrent + native heads",
    MOSS_RECURRENT: "Moss recurrent + native heads",
    MOSS_HEADS: "Native recurrent + Moss heads",
    MOSS_FULL: "Moss recurrent + Moss heads",
}
SHORT_LABELS = {
    NATIVE_NATIVE: "N/N",
    MOSS_RECURRENT: "M/N",
    MOSS_HEADS: "N/M",
    MOSS_FULL: "M/M",
}
COLORS = {
    NATIVE_NATIVE: "#6F6F6F",
    MOSS_RECURRENT: "#0072B2",
    MOSS_HEADS: "#E69F00",
    MOSS_FULL: "#CC79A7",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "font.size": 7,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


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
    if len(rows) != STEPS:
        raise RuntimeError(f"expected {STEPS} rows in {path}, found {len(rows)}")
    if [row["step"] for row in rows] != list(range(1, STEPS + 1)):
        raise RuntimeError(f"incomplete step sequence in {path}")
    values = np.asarray([[row[field] for field in FIELDS[1:]] for row in rows])
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"non-finite training values in {path}")
    return rows


def verify_sources(protocol):
    hashes = {}
    for name, expected in protocol["source_dependencies"].items():
        path = PROJECT / name
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"source hash mismatch for {name}")
        hashes[name] = actual
    return hashes


def read_run(run_root, arm):
    run_dir = run_root / arm
    protocol = json.loads((run_dir / "protocol.json").read_text())
    result = json.loads((run_dir / "result.json").read_text())
    initial = json.loads((run_dir / "initialization.json").read_text())
    evaluation = json.loads(
        (run_dir / "evaluation/summary.json").read_text()
    )
    rows = read_rows(run_dir / "training.csv")
    if protocol["arm"] != arm or result["arm"] != arm:
        raise RuntimeError(f"run identity mismatch for {arm}")
    if evaluation["arm"] != arm:
        raise RuntimeError(f"evaluation identity mismatch for {arm}")
    if result["parameter_count"] != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(f"parameter count mismatch for {arm}")
    checkpoint = Path(result["checkpoint"])
    if not checkpoint.with_suffix(".index").exists():
        raise RuntimeError(f"missing checkpoint for {arm}")
    samples = np.load(run_dir / "evaluation/samples.npy")
    components = np.load(run_dir / "evaluation/local-energy-components.npz")
    conditionals = np.load(
        run_dir / "evaluation/conditional-diagnostics.npz"
    )
    if samples.shape != (EVALUATION_SAMPLES, 100):
        raise RuntimeError(f"unexpected evaluation samples for {arm}")
    for name in ("diagonal", "off_diagonal", "total"):
        if components[name].shape != (EVALUATION_SAMPLES,):
            raise RuntimeError(f"unexpected {name} shape for {arm}")
        if not np.all(np.isfinite(components[name])):
            raise RuntimeError(f"non-finite {name} values for {arm}")
    if not np.allclose(
        components["diagonal"] + components["off_diagonal"],
        components["total"],
        atol=1e-6,
        rtol=1e-6,
    ):
        raise RuntimeError(f"local-energy decomposition mismatch for {arm}")
    if conditionals["entropy"].shape != (EVALUATION_SAMPLES, 100):
        raise RuntimeError(f"conditional entropy shape mismatch for {arm}")
    if conditionals["maximum_probability"].shape != (
        EVALUATION_SAMPLES,
        100,
    ):
        raise RuntimeError(f"conditional maximum shape mismatch for {arm}")
    numeric = [
        value
        for value in evaluation.values()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    if not np.all(np.isfinite(numeric)):
        raise RuntimeError(f"non-finite evaluation summary for {arm}")
    return protocol, result, initial, evaluation, rows, verify_sources(protocol)


def verify_pairing(initializations):
    a = initializations[NATIVE_NATIVE]
    b = initializations[MOSS_RECURRENT]
    c = initializations[MOSS_HEADS]
    d = initializations[MOSS_FULL]
    for arm in ARMS[1:]:
        if (
            initializations[arm]["sine_specific_hashes"]
            != a["sine_specific_hashes"]
        ):
            raise RuntimeError(f"SineKAN initialization differs for {arm}")
    if a["recurrent_hashes"] != c["recurrent_hashes"]:
        raise RuntimeError("native recurrent initialization is not paired")
    if b["recurrent_hashes"] != d["recurrent_hashes"]:
        raise RuntimeError("Moss recurrent initialization is not paired")
    if a["head_hashes"] != b["head_hashes"]:
        raise RuntimeError("native head initialization is not paired")
    if c["head_hashes"] != d["head_hashes"]:
        raise RuntimeError("Moss head initialization is not paired")
    if a["recurrent_hashes"] == b["recurrent_hashes"]:
        raise RuntimeError("native and Moss recurrent initializations are equal")
    if a["head_hashes"] == c["head_hashes"]:
        raise RuntimeError("native and Moss head initializations are equal")


def rolling(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def summarize(arm, protocol, result, initial, evaluation, rows):
    energy = np.asarray([row["energy_per_site"] for row in rows])
    moving = rolling(energy)
    return {
        "arm": arm,
        "label": LABELS[arm],
        "recurrent_initialization": protocol["recurrent_initialization"],
        "head_initialization": protocol["head_initialization"],
        "parameter_count": result["parameter_count"],
        "first_energy_per_site": float(energy[0]),
        "final_energy_per_site": float(energy[-1]),
        "best_single_row_energy_per_site": float(np.min(energy)),
        "best_single_row_step": int(np.argmin(energy) + 1),
        "best_10_step_mean_energy_per_site": float(np.min(moving)),
        "best_10_step_mean_end_step": int(np.argmin(moving) + 10),
        "last_10_mean_energy_per_site": float(np.mean(energy[-10:])),
        "last_50_mean_energy_per_site": float(np.mean(energy[-50:])),
        "last_50_sd_across_correlated_steps": float(
            np.std(energy[-50:], ddof=0)
        ),
        "recorded_training_seconds": result["recorded_step_seconds"],
        "post_trace_median_step_seconds": result[
            "post_trace_median_step_seconds"
        ],
        "initial_candidate_update_hidden_correlation": initial[
            "candidate_update_hidden_correlation"
        ],
        "final_candidate_update_hidden_correlation": result[
            "final_candidate_update_hidden_correlation"
        ],
        **evaluation,
    }


def factorial_effects(summaries, metric):
    a = summaries[NATIVE_NATIVE][metric]
    b = summaries[MOSS_RECURRENT][metric]
    c = summaries[MOSS_HEADS][metric]
    d = summaries[MOSS_FULL][metric]
    return {
        "metric": metric,
        "moss_recurrent_effect_with_native_heads_B_minus_A": b - a,
        "moss_recurrent_effect_with_moss_heads_D_minus_C": d - c,
        "moss_head_effect_with_native_recurrent_C_minus_A": c - a,
        "moss_head_effect_with_moss_recurrent_D_minus_B": d - b,
        "full_moss_package_effect_D_minus_A": d - a,
        "interaction_D_minus_C_minus_B_minus_A": (d - c) - (b - a),
    }


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def panel_label(ax, label):
    ax.text(
        0.01,
        0.98,
        label,
        transform=ax.transAxes,
        va="top",
        fontweight="bold",
        fontsize=8,
    )


def neel_line(ax, label=False):
    ax.axhline(
        NEEL_ENERGY,
        color="#9E3D58",
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        label="Classical Neel, E/N=-0.5" if label else None,
    )


def plot_energy_step(figures, rows_by_arm):
    fig, ax = plt.subplots(figsize=(7.2, 4.1), constrained_layout=True)
    for arm in ARMS:
        rows = rows_by_arm[arm]
        steps = np.asarray([row["step"] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        ax.plot(
            steps,
            energy,
            color=COLORS[arm],
            alpha=0.10,
            linewidth=0.5,
        )
        ax.plot(
            steps[9:],
            rolling(energy),
            color=COLORS[arm],
            linewidth=1.7,
            label=LABELS[arm],
        )
    neel_line(ax, label=True)
    ax.set_xlim(1, STEPS)
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel("Energy per site, E/N")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="upper right", ncol=2)
    save_figure(fig, figures / "figure-01-energy-vs-step")


def plot_energy_time(figures, rows_by_arm):
    fig, ax = plt.subplots(figsize=(7.2, 4.1), constrained_layout=True)
    for arm in ARMS:
        rows = rows_by_arm[arm]
        times = np.asarray(
            [row["cumulative_training_seconds"] for row in rows]
        )
        energy = np.asarray([row["energy_per_site"] for row in rows])
        ax.plot(
            times,
            energy,
            color=COLORS[arm],
            alpha=0.10,
            linewidth=0.5,
        )
        ax.plot(
            times[9:],
            rolling(energy),
            color=COLORS[arm],
            linewidth=1.7,
            label=LABELS[arm],
        )
    neel_line(ax, label=True)
    ax.set_xlim(left=0.0)
    ax.set_xlabel("Cumulative recorded training time (s)")
    ax.set_ylabel("Energy per site, E/N")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="upper right", ncol=2)
    save_figure(fig, figures / "figure-02-energy-vs-time")


def plot_factorial_interaction(figures, summaries):
    fig, (energy_ax, support_ax) = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.4),
        constrained_layout=True,
    )
    x = np.asarray([0, 1])
    for head_label, arms, color in (
        (
            "Native heads",
            (NATIVE_NATIVE, MOSS_RECURRENT),
            "#0072B2",
        ),
        (
            "Moss heads",
            (MOSS_HEADS, MOSS_FULL),
            "#E69F00",
        ),
    ):
        energy_ax.errorbar(
            x,
            [summaries[arm]["total_energy_per_site_mean"] for arm in arms],
            yerr=[
                summaries[arm]["total_energy_per_site_mc_se"]
                for arm in arms
            ],
            marker="o",
            linewidth=1.6,
            capsize=2,
            color=color,
            label=head_label,
        )
        support_ax.plot(
            x,
            [summaries[arm]["exact_neel_fraction"] for arm in arms],
            marker="o",
            linewidth=1.6,
            color=color,
            label=head_label,
        )
    neel_line(energy_ax)
    for ax in (energy_ax, support_ax):
        ax.set_xticks(x, ["Native recurrent", "Moss recurrent"])
        ax.grid(True, alpha=0.20)
    energy_ax.set_ylabel("Fresh evaluation E/N")
    energy_ax.legend(loc="best")
    support_ax.set_ylabel("Exact Neel fraction")
    support_ax.set_ylim(-0.03, 1.03)
    panel_label(energy_ax, "a")
    panel_label(support_ax, "b")
    save_figure(fig, figures / "figure-03-factorial-interaction")


def plot_energy_components_support(figures, summaries):
    fig, (component_ax, support_ax) = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.4),
        constrained_layout=True,
    )
    positions = np.arange(len(ARMS))
    diagonal = np.asarray(
        [summaries[arm]["diagonal_energy_per_site_mean"] for arm in ARMS]
    )
    off_diagonal = np.asarray(
        [summaries[arm]["off_diagonal_energy_per_site_mean"] for arm in ARMS]
    )
    component_ax.bar(
        positions,
        diagonal,
        color="#B8C0CC",
        width=0.66,
        label="Diagonal",
    )
    component_ax.bar(
        positions,
        off_diagonal,
        bottom=diagonal,
        color=[COLORS[arm] for arm in ARMS],
        width=0.66,
        label="Off-diagonal",
    )
    component_ax.set_xticks(
        positions,
        [SHORT_LABELS[arm] for arm in ARMS],
    )
    component_ax.set_ylabel("Fresh evaluation E/N")
    component_ax.grid(axis="y", alpha=0.20)
    component_ax.legend(loc="upper right")
    width = 0.34
    support_ax.bar(
        positions - width / 2,
        [summaries[arm]["unique_fraction"] for arm in ARMS],
        width=width,
        color="#4C78A8",
        label="Unique fraction",
    )
    support_ax.bar(
        positions + width / 2,
        [summaries[arm]["exact_neel_fraction"] for arm in ARMS],
        width=width,
        color="#D55E00",
        label="Exact Neel fraction",
    )
    support_ax.set_xticks(
        positions,
        [SHORT_LABELS[arm] for arm in ARMS],
    )
    support_ax.set_ylabel("Fraction of 2,000 samples")
    support_ax.set_ylim(0.0, 1.08)
    support_ax.grid(axis="y", alpha=0.20)
    support_ax.legend(loc="best")
    fig.supxlabel(
        "Recurrent / head initialization (N = native, M = Moss)",
        fontsize=7,
    )
    panel_label(component_ax, "a")
    panel_label(support_ax, "b")
    save_figure(fig, figures / "figure-04-energy-components-and-support")


def plot_mechanism(figures, summaries):
    fig, (confidence_ax, ratio_ax) = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.4),
        constrained_layout=True,
    )
    positions = np.arange(len(ARMS))
    colors = [COLORS[arm] for arm in ARMS]
    confidence_ax.bar(
        positions,
        [summaries[arm]["fraction_conditionals_above_099"] for arm in ARMS],
        color=colors,
        width=0.66,
    )
    confidence_ax.set_xticks(
        positions,
        [SHORT_LABELS[arm] for arm in ARMS],
    )
    confidence_ax.set_ylabel("Conditionals with max p > 0.99")
    confidence_ax.set_ylim(0.0, 1.03)
    confidence_ax.grid(axis="y", alpha=0.20)
    ratio_ax.bar(
        positions,
        [summaries[arm]["mean_connected_ratio_magnitude"] for arm in ARMS],
        color=colors,
        width=0.66,
    )
    ratio_ax.set_xticks(
        positions,
        [SHORT_LABELS[arm] for arm in ARMS],
    )
    ratio_ax.set_ylabel("Mean connected amplitude ratio")
    ratio_ax.grid(axis="y", alpha=0.20)
    fig.supxlabel(
        "Recurrent / head initialization (N = native, M = Moss)",
        fontsize=7,
    )
    panel_label(confidence_ax, "a")
    panel_label(ratio_ax, "b")
    save_figure(fig, figures / "figure-05-conditional-support-mechanism")


def plot_timing(figures, summaries, rows_by_arm):
    fig, (curve_ax, total_ax) = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.4),
        constrained_layout=True,
    )
    for arm in ARMS:
        curve_ax.plot(
            [row["step"] for row in rows_by_arm[arm]],
            [row["step_seconds"] for row in rows_by_arm[arm]],
            color=COLORS[arm],
            linewidth=0.7,
            label=LABELS[arm],
        )
    curve_ax.set_yscale("log")
    curve_ax.set_xlabel("Training step")
    curve_ax.set_ylabel("Step time (s; log scale)")
    curve_ax.grid(True, which="both", alpha=0.20)
    curve_ax.legend(loc="upper right", fontsize=5.6)
    positions = np.arange(len(ARMS))
    totals = [
        summaries[arm]["recorded_training_seconds"] for arm in ARMS
    ]
    bars = total_ax.bar(
        positions,
        totals,
        color=[COLORS[arm] for arm in ARMS],
        width=0.66,
    )
    total_ax.set_xticks(positions, ["A", "B", "C", "D"])
    total_ax.set_xlabel("Factorial arm")
    total_ax.set_ylabel("Recorded training time (s)")
    total_ax.grid(axis="y", alpha=0.20)
    for bar, value in zip(bars, totals):
        total_ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=6,
        )
    total_ax.set_ylim(top=max(totals) * 1.14)
    panel_label(curve_ax, "a")
    panel_label(total_ax, "b")
    save_figure(fig, figures / "figure-06-training-time")


def build_reports(output, summaries, effects):
    a = summaries[NATIVE_NATIVE]
    b = summaries[MOSS_RECURRENT]
    c = summaries[MOSS_HEADS]
    d = summaries[MOSS_FULL]
    escaped = [
        LABELS[arm]
        for arm in ARMS
        if summaries[arm]["total_energy_per_site_mean"] < -0.55
    ]
    escaped_text = ", ".join(escaped) if escaped else "none"
    report = f"""# SineGRU Moss-compatible initialization factorial

## Answer

Under the locked seed-{SEED} finite-budget protocol, the arms with fresh
evaluation energy below -0.55 E/N were: {escaped_text}.

The full compatible Moss initialization did not rescue SineGRU from the
Neel-like basin. Relative to native initialization, it changed fresh energy by
only {effects['full_moss_package_effect_D_minus_A']:+.8f} E/N, while retaining
{d['exact_neel_fraction']:.2%} exact-Neel samples and an off-diagonal
contribution of only {d['off_diagonal_energy_per_site_mean']:.8f} E/N.

| Arm | Last-10 train E/N | Fresh E/N +/- MC SE | Off-diagonal E/N | Exact Neel | Unique fraction |
|---|---:|---:|---:|---:|---:|
| Native recurrent + native heads | {a['last_10_mean_energy_per_site']:.8f} | {a['total_energy_per_site_mean']:.8f} +/- {a['total_energy_per_site_mc_se']:.8f} | {a['off_diagonal_energy_per_site_mean']:.8f} | {a['exact_neel_fraction']:.3f} | {a['unique_fraction']:.3f} |
| Moss recurrent + native heads | {b['last_10_mean_energy_per_site']:.8f} | {b['total_energy_per_site_mean']:.8f} +/- {b['total_energy_per_site_mc_se']:.8f} | {b['off_diagonal_energy_per_site_mean']:.8f} | {b['exact_neel_fraction']:.3f} | {b['unique_fraction']:.3f} |
| Native recurrent + Moss heads | {c['last_10_mean_energy_per_site']:.8f} | {c['total_energy_per_site_mean']:.8f} +/- {c['total_energy_per_site_mc_se']:.8f} | {c['off_diagonal_energy_per_site_mean']:.8f} | {c['exact_neel_fraction']:.3f} | {c['unique_fraction']:.3f} |
| Moss recurrent + Moss heads | {d['last_10_mean_energy_per_site']:.8f} | {d['total_energy_per_site_mean']:.8f} +/- {d['total_energy_per_site_mc_se']:.8f} | {d['off_diagonal_energy_per_site_mean']:.8f} | {d['exact_neel_fraction']:.3f} | {d['unique_fraction']:.3f} |

## Factorial contrasts

Negative energy differences favor the Moss-derived setting:

- Moss recurrent effect with native heads (B-A):
  {effects['moss_recurrent_effect_with_native_heads_B_minus_A']:+.8f} E/N.
- Moss recurrent effect with Moss heads (D-C):
  {effects['moss_recurrent_effect_with_moss_heads_D_minus_C']:+.8f} E/N.
- Moss head effect with native recurrent paths (C-A):
  {effects['moss_head_effect_with_native_recurrent_C_minus_A']:+.8f} E/N.
- Moss head effect with Moss recurrent paths (D-B):
  {effects['moss_head_effect_with_moss_recurrent_D_minus_B']:+.8f} E/N.
- Full compatible Moss package (D-A):
  {effects['full_moss_package_effect_D_minus_A']:+.8f} E/N.
- Interaction:
  {effects['interaction_D_minus_C_minus_B_minus_A']:+.8f} E/N.

## Initialization contract

The intervention uses a fresh, untrained original Moss H64 model. No trained
Moss checkpoint is loaded. Candidate/update hidden slices, their biases,
Wmerge, and compatible Dense heads are mapped exactly. Every SineKAN-specific
tensor remains at the native SineGRU initialization and is bitwise paired
across all four arms.

## Claim candidates

- Claim:
  The full compatible Moss initialization changed fresh seed-101 energy by
  {effects['full_moss_package_effect_D_minus_A']:+.8f} E/N relative to the
  native initialization.
  - Source evidence: 2,000 fresh samples per fixed checkpoint, complete
    500-update training curves, and exact initialization pairing tests.
  - Allowed wording: descriptive effect within seed 101 and this finite budget.
  - Forbidden stronger wording: statistically significant or seed-robust
    improvement, or proof that initialization is the unique cause.
  - Uncertainty: one independent training seed.
  - Next check: repeat the decision-changing arms across paired seeds.
  - Decision: keep as a controlled single-seed initialization result.

## Evidence boundary

The 2,000 samples per checkpoint estimate Monte Carlo uncertainty for fixed
trained models. They are not 2,000 independent training replicates. Training
rows are correlated optimizer states, so no p-value or between-seed confidence
interval is valid.
"""
    (output / "analysis-report.md").write_text(report)
    stats = f"""# Statistical appendix

- Independent training seeds per arm: 1 (seed {SEED}).
- Fresh samples per checkpoint: {EVALUATION_SAMPLES}.
- Fresh evaluation batching: one full 2,000-sample by 200-bond batch per arm.
- Primary metric: fresh mean total local energy per site; lower is better.
- Uncertainty: sample-level Monte Carlo standard error for each fixed
  checkpoint.
- Sequential training rows: {STEPS} correlated optimizer states per arm.
- Inferential tests: none; n=1 training seed makes significance tests invalid.
- Between-seed effect size or confidence interval: not estimable.
- Rows excluded or downsampled: none.
- Multiple comparisons: factorial contrasts are descriptive and untested.
"""
    (output / "stats-appendix.md").write_text(stats)
    catalog = """# Figure catalog

## Figure 1: Energy versus training step

- Purpose: compare basin trajectories under the four paired initialization
  settings.
- Data: every training row; faint raw rows plus a 10-step moving mean.
- Observation: identify which arms cross and remain below the classical
  -0.5/site basin.
- Interpretation: descriptive seed-101 optimization behavior.
- Decision impact: selects arms for paired-seed replication.

## Figure 2: Energy versus recorded training time

- Purpose: show that any energy difference is not an artifact of unequal
  update counts and expose runtime differences.
- Data: every training row and synchronized step timing.
- Interpretation: time-budget view of the same finite training trajectories.

## Figure 3: Factorial interaction

- Purpose: localize recurrent-path, head, and interaction effects.
- Data: fresh checkpoint energy with sample-level MC SE and exact-Neel
  fraction from 2,000 samples per arm.
- Interpretation: nonparallel lines indicate a descriptive interaction within
  seed 101, not an inferential interaction test.

## Figure 4: Energy components and support

- Purpose: distinguish diagonal Neel energy from off-diagonal quantum
  contribution and sampling diversity.
- Data: all 2,000 fresh samples per arm.
- Arm code: recurrent/head initialization; N is native and M is Moss.
- Interpretation: escape requires distributed support and substantial
  off-diagonal energy together.

## Figure 5: Conditional-support mechanism

- Purpose: connect probability saturation to Hamiltonian-connected amplitude
  ratios.
- Data: all conditional logits and opposite-bond ratios from fresh samples.
- Arm code: recurrent/head initialization; N is native and M is Moss.
- Interpretation: tests whether an initialization changes support geometry.

## Figure 6: Training time

- Purpose: record tracing and recurring update cost for reproducibility.
- Data: every synchronized per-step duration.
- Interpretation: computational diagnostic only.

All figures are exported as editable SVG/PDF and 600-dpi PNG/TIFF.
"""
    (output / "figure-catalog.md").write_text(catalog)
    qa = f"""# Figure and analysis QA

- Core conclusion: determine whether compatible untrained Moss initialization
  changes finite-budget SineGRU basin escape.
- Figure archetype: quantitative grid with energy trajectory as hero evidence.
- Backend: Python/matplotlib exclusively.
- Final width: 7.2 inches, double-column style.
- Source rows: {len(ARMS) * STEPS} training rows and
  {len(ARMS) * EVALUATION_SAMPLES} fresh samples.
- Exclusions/downsampling: none.
- Smoothing: 10-step arithmetic moving mean for visualization only; raw rows
  remain shown.
- Error bars: sample-level MC SE for fixed checkpoints, not seed uncertainty.
- Vector text: editable SVG and TrueType PDF.
- Raster exports: PNG and TIFF at 600 dpi.
- Evaluation history: the first full-batch evaluation directories are retained
  as evaluation_pre_stable_entropy. Current evaluation directories rerun the
  same checkpoints, seed, and full batch using the mathematically equivalent
  log-softmax entropy expression; no clamp or replacement value is used.
- Reviewer risk: only one independent training seed; no significance claim.
"""
    (output / "qa-notes.md").write_text(qa)


def main():
    args = parse_args()
    configure_matplotlib()
    run_root = args.run_root.resolve()
    output = (args.output or (run_root / "analysis-output")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    figures = output / "figures"
    figures.mkdir()
    protocols = {}
    results = {}
    initializations = {}
    evaluations = {}
    rows_by_arm = {}
    hashes = {}
    for arm in ARMS:
        (
            protocols[arm],
            results[arm],
            initializations[arm],
            evaluations[arm],
            rows_by_arm[arm],
            hashes[arm],
        ) = read_run(run_root, arm)
    reference = protocols[NATIVE_NATIVE]
    for arm in ARMS[1:]:
        for field in MATCHED_FIELDS:
            if protocols[arm][field] != reference[field]:
                raise RuntimeError(
                    f"matched protocol field differs for {arm}: {field}"
                )
        if hashes[arm] != hashes[NATIVE_NATIVE]:
            raise RuntimeError(f"source hashes differ for {arm}")
        if (
            protocols[arm]["initialization_metadata"]["snapshot_sha256"]
            != reference["initialization_metadata"]["snapshot_sha256"]
        ):
            raise RuntimeError(f"initialization snapshot differs for {arm}")
    verify_pairing(initializations)

    summaries = {
        arm: summarize(
            arm,
            protocols[arm],
            results[arm],
            initializations[arm],
            evaluations[arm],
            rows_by_arm[arm],
        )
        for arm in ARMS
    }
    effects = factorial_effects(summaries, "total_energy_per_site_mean")
    training_effects = factorial_effects(
        summaries,
        "last_10_mean_energy_per_site",
    )
    summary_rows = [summaries[arm] for arm in ARMS]
    write_csv(output / "numeric-summary.csv", summary_rows)
    (output / "numeric-summary.json").write_text(
        json.dumps({"summaries": summaries}, indent=2) + "\n"
    )
    write_csv(output / "factorial-effects.csv", [effects, training_effects])
    (output / "factorial-effects.json").write_text(
        json.dumps(
            {
                "fresh_evaluation": effects,
                "training_last10": training_effects,
            },
            indent=2,
        )
        + "\n"
    )
    combined = []
    for arm in ARMS:
        combined.extend(
            {
                "arm": arm,
                "label": LABELS[arm],
                "recurrent_initialization": protocols[arm][
                    "recurrent_initialization"
                ],
                "head_initialization": protocols[arm][
                    "head_initialization"
                ],
                **row,
            }
            for row in rows_by_arm[arm]
        )
    write_csv(output / "combined-training.csv", combined)
    audit = {
        "matched_fields": list(MATCHED_FIELDS),
        "source_hashes_verified": hashes[NATIVE_NATIVE],
        "initialization_snapshot_sha256": reference[
            "initialization_metadata"
        ]["snapshot_sha256"],
        "factorial_pairing_verified": True,
        "sinekan_specific_initialization_bitwise_paired": True,
        "seed_count_per_arm": 1,
        "inferential_statistics_performed": False,
        "evaluation_batching": reference["evaluation_batching"],
        "training_row_count": len(combined),
        "evaluation_sample_count": len(ARMS) * EVALUATION_SAMPLES,
        "analyzer_sha256": sha256(Path(__file__)),
        "evaluator_sha256": sha256(PROJECT / "evaluate_checkpoint.py"),
    }
    (output / "protocol-audit.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )

    plot_energy_step(figures, rows_by_arm)
    plot_energy_time(figures, rows_by_arm)
    plot_factorial_interaction(figures, summaries)
    plot_energy_components_support(figures, summaries)
    plot_mechanism(figures, summaries)
    plot_timing(figures, summaries, rows_by_arm)
    build_reports(output, summaries, effects)
    print(
        "ANALYSIS_DONE "
        f"output={output} "
        f"full_package_effect="
        f"{effects['full_moss_package_effect_D_minus_A']:+.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
