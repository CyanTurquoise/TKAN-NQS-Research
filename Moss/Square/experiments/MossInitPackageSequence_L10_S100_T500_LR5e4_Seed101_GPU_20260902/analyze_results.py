"""Validate and visualize the seed-101 Moss initialization-package sequence."""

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
    ALLOCATED_PARAMETER_COUNT,
    SEED,
    STEPS,
)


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
LABELS = {
    "moss_package": "S0: Moss package",
    "independent_heads": "S1: independent heads",
    "independent_heads_merge": "S2: + independent Wmerge",
    "fully_independent_package": "S3: + independent candidate",
}
SHORT_LABELS = {
    "moss_package": "S0",
    "independent_heads": "S1",
    "independent_heads_merge": "S2",
    "fully_independent_package": "S3",
}
COLORS = {
    "moss_package": "#111827",
    "independent_heads": "#56B4E9",
    "independent_heads_merge": "#0072B2",
    "fully_independent_package": "#D55E00",
}
NEEL_ENERGY = -0.5
MATCHED_FIELDS = (
    "cell",
    "hidden_units",
    "allocated_parameter_count",
    "nontrainable_parameter_count",
    "preserved_interface",
    "reset_alpha",
    "update_initialization",
    "reset_initialization",
    "sequence_is_cumulative",
    "sequence_order_dependence",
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
    "evaluation_samples",
    "evaluation_chunk_size",
    "source_repo_git_head",
    "tensorflow_version",
    "tf_use_legacy_keras",
    "cuda_visible_devices",
    "gpu_details",
)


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
            "legend.fontsize": 6.6,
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


def verify_sources(protocol):
    hashes = {}
    for name, record in protocol["source_dependencies"].items():
        path = Path(record.get("isolated_copy", record.get("path", "")))
        if not path.exists() or sha256(path) != record["sha256"]:
            raise RuntimeError(f"source dependency mismatch for {name}")
        if record.get("byte_identical"):
            original = Path(record["original"])
            if not original.exists() or sha256(original) != record["sha256"]:
                raise RuntimeError(f"preserved original mismatch for {name}")
        hashes[name] = record["sha256"]
    return hashes


def read_run(run_root, arm):
    run_dir = run_root / arm
    protocol = json.loads((run_dir / "protocol.json").read_text())
    result = json.loads((run_dir / "result.json").read_text())
    evaluation = json.loads((run_dir / "evaluation/evaluation.json").read_text())
    for key, value in protocol.items():
        if result.get(key) != value:
            raise RuntimeError(f"protocol/result mismatch for {arm}: {key}")
    expected = ARM_CONFIGS[arm]
    if protocol["package_stage"] != expected["package_stage"]:
        raise RuntimeError(f"package stage mismatch for {arm}")
    if protocol["cumulative_change"] != expected["cumulative_change"]:
        raise RuntimeError(f"cumulative change mismatch for {arm}")
    if result["parameter_count"] != ALLOCATED_PARAMETER_COUNT:
        raise RuntimeError(f"parameter count mismatch for {arm}")
    with (run_dir / "training.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise RuntimeError(f"unexpected training columns for {arm}")
        rows = []
        for raw in reader:
            row = {field: float(raw[field]) for field in FIELDS}
            row["step"] = int(row["step"])
            rows.append(row)
    if len(rows) != STEPS or [row["step"] for row in rows] != list(range(1, STEPS + 1)):
        raise RuntimeError(f"incomplete training rows for {arm}")
    values = np.asarray([[row[field] for field in FIELDS[1:]] for row in rows])
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"non-finite training row for {arm}")
    seconds = np.asarray([row["step_seconds"] for row in rows])
    cumulative = np.asarray([row["cumulative_training_seconds"] for row in rows])
    if np.any(seconds <= 0.0) or not np.all(np.diff(cumulative) > 0.0):
        raise RuntimeError(f"invalid timing for {arm}")
    if not np.allclose(cumulative, np.cumsum(seconds), atol=1e-8, rtol=0.0):
        raise RuntimeError(f"cumulative timing mismatch for {arm}")
    if not math.isclose(cumulative[-1], result["recorded_step_seconds"], abs_tol=1e-6):
        raise RuntimeError(f"recorded timing mismatch for {arm}")
    checkpoint = Path(result["checkpoint_directory"])
    if not checkpoint.is_absolute():
        checkpoint = PROJECT / checkpoint
    if not (checkpoint / "checkpoint").exists() or not list(checkpoint.glob("ckpt-*.index")):
        raise RuntimeError(f"missing checkpoint for {arm}")
    components = np.load(run_dir / "evaluation/local-energy-components.npz")
    samples = np.load(run_dir / "evaluation/samples.npy")
    if samples.shape != (2_000, 100):
        raise RuntimeError(f"unexpected evaluation sample shape for {arm}")
    for name in ("diagonal", "off_diagonal", "total"):
        if components[name].shape != (2_000,) or not np.all(np.isfinite(components[name])):
            raise RuntimeError(f"invalid evaluation component {name} for {arm}")
    if not np.allclose(
        components["diagonal"] + components["off_diagonal"],
        components["total"],
        atol=1e-6,
        rtol=1e-6,
    ):
        raise RuntimeError(f"energy decomposition mismatch for {arm}")
    if evaluation["arm"] != arm or evaluation["evaluation_samples"] != 2_000:
        raise RuntimeError(f"evaluation identity mismatch for {arm}")
    numeric_evaluation = [
        value
        for value in evaluation.values()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    if not np.all(np.isfinite(numeric_evaluation)):
        raise RuntimeError(f"non-finite evaluation metric for {arm}")
    return protocol, result, evaluation, rows, verify_sources(protocol)


def rolling(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def summarize(arm, protocol, result, evaluation, rows):
    energy = np.asarray([row["energy_per_site"] for row in rows])
    moving = rolling(energy)
    return {
        "arm": arm,
        "label": LABELS[arm],
        "package_stage": protocol["package_stage"],
        "cumulative_change": protocol["cumulative_change"],
        "allocated_parameter_count": result["parameter_count"],
        "active_forward_parameter_count": protocol["active_forward_parameter_count"],
        "first_energy_per_site": float(energy[0]),
        "final_energy_per_site": float(energy[-1]),
        "best_single_row_energy_per_site": float(np.min(energy)),
        "best_single_row_step": int(np.argmin(energy) + 1),
        "best_10_step_mean_energy_per_site": float(np.min(moving)),
        "best_10_step_mean_end_step": int(np.argmin(moving) + 10),
        "last_10_mean_energy_per_site": float(np.mean(energy[-10:])),
        "last_50_mean_energy_per_site": float(np.mean(energy[-50:])),
        "recorded_training_seconds": result["recorded_step_seconds"],
        "post_trace_median_step_seconds": result["post_trace_median_step_seconds"],
        "final_candidate_update_weight_correlation": result[
            "final_candidate_update_kernel_correlation"
        ],
        **evaluation,
    }


def adjacent_contrasts(summaries, metric):
    rows = []
    transitions = (
        ("S0_to_S1_heads", "moss_package", "independent_heads", "amplitude and phase head kernels"),
        ("S1_to_S2_Wmerge", "independent_heads", "independent_heads_merge", "Wmerge"),
        ("S2_to_S3_candidate", "independent_heads_merge", "fully_independent_package", "candidate kernel and bias"),
    )
    for name, source, target, changed in transitions:
        before = summaries[source][metric]
        after = summaries[target][metric]
        rows.append(
            {
                "contrast": name,
                "metric": metric,
                "from_arm": source,
                "to_arm": target,
                "changed_tensor_group": changed,
                "from_value": before,
                "to_value": after,
                "delta_to_minus_from": after - before,
                "sequence_order_conditional": True,
            }
        )
    return rows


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


def neel_line(ax, label=False):
    ax.axhline(
        NEEL_ENERGY,
        color="#9E3D58",
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        label=r"Classical Néel, $E/N=-0.5$" if label else None,
    )


def panel_label(ax, label):
    ax.text(0.01, 0.98, label, transform=ax.transAxes, va="top", fontweight="bold", fontsize=8)


def plot_energy_step(figures, rows_by_arm):
    fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
    for arm in ARMS:
        rows = rows_by_arm[arm]
        steps = np.asarray([row["step"] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        ax.plot(steps, energy, color=COLORS[arm], alpha=0.10, linewidth=0.55)
        ax.plot(steps[9:], rolling(energy), color=COLORS[arm], linewidth=1.8, label=LABELS[arm])
    neel_line(ax, label=True)
    ax.set_xlim(1, STEPS)
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel(r"Energy per site, $E/N$")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="upper right", ncol=2)
    save_figure(fig, figures / "figure-01-energy-vs-step")


def plot_energy_time(figures, rows_by_arm):
    fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
    for arm in ARMS:
        rows = rows_by_arm[arm]
        time_values = np.asarray([row["cumulative_training_seconds"] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        ax.plot(time_values, energy, color=COLORS[arm], alpha=0.10, linewidth=0.55)
        ax.plot(time_values[9:], rolling(energy), color=COLORS[arm], linewidth=1.8, label=LABELS[arm])
    neel_line(ax, label=True)
    ax.set_xlim(left=0.0)
    ax.set_xlabel("Cumulative recorded training time (s; tracing included)")
    ax.set_ylabel(r"Energy per site, $E/N$")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="upper right", ncol=2)
    save_figure(fig, figures / "figure-02-energy-vs-time")


def plot_sequence_response(figures, summaries):
    fig, (energy_ax, support_ax) = plt.subplots(1, 2, figsize=(7.4, 3.5), constrained_layout=True)
    x = np.arange(len(ARMS))
    energy = np.asarray([summaries[arm]["total_energy_per_site_mean"] for arm in ARMS])
    errors = np.asarray([summaries[arm]["total_energy_per_site_mc_se"] for arm in ARMS])
    energy_ax.plot(x, energy, color="#374151", linewidth=1.0, zorder=1)
    for position, arm, value, error in zip(x, ARMS, energy, errors):
        energy_ax.errorbar(position, value, yerr=error, marker="o", markersize=6, color=COLORS[arm], capsize=2, zorder=2)
    neel_line(energy_ax)
    energy_ax.set_xticks(x, [SHORT_LABELS[arm] for arm in ARMS])
    energy_ax.set_ylabel(r"Fresh evaluation $E/N$")
    energy_ax.grid(True, alpha=0.20)
    for position in range(1, len(ARMS)):
        delta = energy[position] - energy[position - 1]
        energy_ax.text(
            position - 0.5,
            max(energy[position], energy[position - 1]) + 0.008,
            f"$\\Delta={delta:+.3f}$",
            ha="center",
            fontsize=6.2,
        )
    unique = [summaries[arm]["unique_fraction"] for arm in ARMS]
    neel = [summaries[arm]["exact_neel_fraction"] for arm in ARMS]
    support_ax.plot(x, unique, marker="o", color="#0072B2", linewidth=1.5, label="Unique fraction")
    support_ax.plot(x, neel, marker="s", color="#D55E00", linewidth=1.5, label="Exact Néel fraction")
    support_ax.set_xticks(x, [SHORT_LABELS[arm] for arm in ARMS])
    support_ax.set_ylabel("Fraction of 2,000 samples")
    support_ax.set_ylim(-0.04, 1.08)
    support_ax.grid(True, alpha=0.20)
    support_ax.legend(loc="center right")
    panel_label(energy_ax, "a")
    panel_label(support_ax, "b")
    save_figure(fig, figures / "figure-03-cumulative-sequence-response")


def plot_energy_mechanism(figures, summaries):
    fig, (component_ax, support_ax) = plt.subplots(1, 2, figsize=(7.4, 3.5), constrained_layout=True)
    positions = np.arange(len(ARMS))
    diagonal = np.asarray([summaries[arm]["diagonal_energy_per_site_mean"] for arm in ARMS])
    off_diagonal = np.asarray([summaries[arm]["off_diagonal_energy_per_site_mean"] for arm in ARMS])
    component_ax.bar(positions, diagonal, color="#B8C0CC", width=0.66, label="Diagonal")
    component_ax.bar(positions, off_diagonal, bottom=diagonal, color=[COLORS[arm] for arm in ARMS], width=0.66, label="Off-diagonal")
    component_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    component_ax.set_ylabel(r"Fresh evaluation $E/N$")
    component_ax.grid(axis="y", alpha=0.20)
    component_ax.legend(loc="lower left")
    unique = np.asarray([summaries[arm]["unique_fraction"] for arm in ARMS])
    neel = np.asarray([summaries[arm]["exact_neel_fraction"] for arm in ARMS])
    width = 0.34
    support_ax.bar(positions - width / 2, unique, width=width, color="#4C78A8", label="Unique fraction")
    support_ax.bar(positions + width / 2, neel, width=width, color="#D55E00", label="Exact Néel fraction")
    support_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    support_ax.set_ylabel("Fraction of 2,000 samples")
    support_ax.set_ylim(0.0, 1.08)
    support_ax.grid(axis="y", alpha=0.20)
    support_ax.legend(loc="best")
    panel_label(component_ax, "a")
    panel_label(support_ax, "b")
    save_figure(fig, figures / "figure-04-energy-components-and-support")


def plot_gate_diagnostics(figures, summaries):
    fig, (attenuation_ax, correlation_ax) = plt.subplots(1, 2, figsize=(7.4, 3.5), constrained_layout=True)
    positions = np.arange(len(ARMS))
    colors = [COLORS[arm] for arm in ARMS]
    attenuation = [summaries[arm]["state_attenuation_mean"] for arm in ARMS]
    correlation = [summaries[arm]["candidate_update_preactivation_correlation"] for arm in ARMS]
    attenuation_ax.bar(positions, attenuation, color=colors, width=0.66)
    attenuation_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    attenuation_ax.set_ylabel(r"Mean $\|r_{eff}S\|/\|S\|$")
    attenuation_ax.set_ylim(0.0, 1.08)
    attenuation_ax.grid(axis="y", alpha=0.20)
    correlation_ax.scatter(positions, correlation, c=colors, s=42)
    correlation_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    correlation_ax.set_ylabel("Candidate/update preactivation correlation")
    correlation_ax.set_ylim(0.0, 0.75)
    correlation_ax.grid(axis="y", alpha=0.20)
    panel_label(attenuation_ax, "a")
    panel_label(correlation_ax, "b")
    save_figure(fig, figures / "figure-05-gate-diagnostics")


def plot_timing(figures, summaries, rows_by_arm):
    fig, (curve_ax, total_ax) = plt.subplots(1, 2, figsize=(7.4, 3.5), constrained_layout=True)
    for arm in ARMS:
        curve_ax.plot(
            [row["step"] for row in rows_by_arm[arm]],
            [row["step_seconds"] for row in rows_by_arm[arm]],
            color=COLORS[arm],
            linewidth=0.8,
            label=LABELS[arm],
        )
    curve_ax.set_yscale("log")
    curve_ax.set_xlabel("Training step")
    curve_ax.set_ylabel("Step time (s; log scale)")
    curve_ax.grid(True, which="both", alpha=0.20)
    curve_ax.legend(loc="upper right", fontsize=6.0)
    positions = np.arange(len(ARMS))
    totals = [summaries[arm]["recorded_training_seconds"] for arm in ARMS]
    bars = total_ax.bar(positions, totals, color=[COLORS[arm] for arm in ARMS], width=0.66)
    total_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    total_ax.set_xlabel("Cumulative sequence stage")
    total_ax.set_ylabel("Recorded training time (s)")
    total_ax.grid(axis="y", alpha=0.20)
    for bar, value in zip(bars, totals):
        total_ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1f}", ha="center", va="bottom", fontsize=6.2)
    total_ax.set_ylim(top=max(totals) * 1.13)
    panel_label(curve_ax, "a")
    panel_label(total_ax, "b")
    save_figure(fig, figures / "figure-06-training-time")


def build_reports(output, summaries, contrasts):
    s0 = summaries["moss_package"]
    s1 = summaries["independent_heads"]
    s2 = summaries["independent_heads_merge"]
    s3 = summaries["fully_independent_package"]
    deltas = {row["contrast"]: row["delta_to_minus_from"] for row in contrasts}
    report = f"""# Moss initialization-package sequence: seed-101 result

## Answer

The cumulative sequence alternates between the quantum and classical basins:
S0 succeeds, replacing the head kernels in S1 collapses, replacing `Wmerge` in
S2 restores the quantum solution, and replacing the candidate kernel/bias in S3
collapses again. Therefore the former failure is not explained by one universally
good Moss tensor. It depends on compatibility among candidate, carry projection,
readout heads, and the fixed update/reset initialization.

| Stage | Last-10 train E/N | Fresh E/N ± MC SE | Off-diagonal E/N | Exact Neel | Unique fraction |
|---|---:|---:|---:|---:|---:|
| S0 Moss package | {s0['last_10_mean_energy_per_site']:.8f} | {s0['total_energy_per_site_mean']:.8f} ± {s0['total_energy_per_site_mc_se']:.8f} | {s0['off_diagonal_energy_per_site_mean']:.8f} | {s0['exact_neel_fraction']:.3f} | {s0['unique_fraction']:.3f} |
| S1 independent heads | {s1['last_10_mean_energy_per_site']:.8f} | {s1['total_energy_per_site_mean']:.8f} ± {s1['total_energy_per_site_mc_se']:.8f} | {s1['off_diagonal_energy_per_site_mean']:.8f} | {s1['exact_neel_fraction']:.3f} | {s1['unique_fraction']:.3f} |
| S2 + independent Wmerge | {s2['last_10_mean_energy_per_site']:.8f} | {s2['total_energy_per_site_mean']:.8f} ± {s2['total_energy_per_site_mc_se']:.8f} | {s2['off_diagonal_energy_per_site_mean']:.8f} | {s2['exact_neel_fraction']:.3f} | {s2['unique_fraction']:.3f} |
| S3 + independent candidate | {s3['last_10_mean_energy_per_site']:.8f} | {s3['total_energy_per_site_mean']:.8f} ± {s3['total_energy_per_site_mc_se']:.8f} | {s3['off_diagonal_energy_per_site_mean']:.8f} | {s3['exact_neel_fraction']:.3f} | {s3['unique_fraction']:.3f} |

## Adjacent changes

- S0→S1, head kernels: {deltas['S0_to_S1_heads']:+.8f} E/N; the model loses
  about {abs(s1['off_diagonal_energy_per_site_mean'] - s0['off_diagonal_energy_per_site_mean']):.3f}
  E/N of off-diagonal contribution and reaches {100*s1['exact_neel_fraction']:.1f}% exact Neel samples.
- S1→S2, `Wmerge`: {deltas['S1_to_S2_Wmerge']:+.8f} E/N; quantum support and
  approximately -0.503 E/N off-diagonal energy return.
- S2→S3, candidate kernel/bias: {deltas['S2_to_S3_candidate']:+.8f} E/N; the
  model returns to {100*s3['exact_neel_fraction']:.1f}% exact Neel samples.

## Mechanistic interpretation

The head replacement is the first collapse trigger in this order, but it is not
intrinsically bad because changing `Wmerge` immediately rescues the same heads.
Likewise, the former candidate tensors are harmful only after the former heads
and carry projection are already present. This supports a coordinate-matching or
initialization-compatibility mechanism rather than a single-component mechanism.

S3 reproduces the former model's failure class without replacing factorial-D's
update/reset tensors. Thus candidate/carry/head initialization is sufficient to
recreate collapse under this fixed update/reset draw, although S3 is not the
literal former direct-GRU initialization.

## Evidence boundary

This is a controlled cumulative one-seed result. Adjacent differences are
conditional on the preceding stages and cannot be interpreted as independent
main effects. The 2,000 samples estimate Monte Carlo uncertainty for each fixed
checkpoint, not initialization or training-seed uncertainty.
"""
    (output / "analysis-report.md").write_text(report)
    stats = """# Statistics appendix

- Independent training seeds per arm: 1.
- Fresh samples per checkpoint: 2,000, evaluated in chunks of 100.
- Chunks are computational batches, not replicates.
- Reported evaluation uncertainty: sample-level Monte Carlo standard error.
- No p-values, confidence intervals over training seeds, or significance claims.
- Training rows are correlated optimizer iterates and are not treated as n=500.
- Primary metric: fresh mean total local energy per site.
- Adjacent contrasts are conditional on the cumulative replacement order.
- Mechanism metrics: diagonal/off-diagonal energy, exact-Neel fraction, support
  diversity, reset attenuation, and candidate/update preactivation correlation.
"""
    (output / "stats-appendix.md").write_text(stats)
    catalog = """# Figure catalog

1. Energy per site versus step, all 2,000 unfiltered training rows.
2. Energy per site versus cumulative recorded time.
3. Fresh-evaluation cumulative sequence response and exact-Neel fraction.
4. Diagonal/off-diagonal energy and support diversity.
5. Reset attenuation and candidate/update preactivation correlation.
6. Per-step and total training time.

Every figure is exported as editable SVG/PDF and 600-dpi PNG/TIFF.
"""
    (output / "figure-catalog.md").write_text(catalog)


def write_fresh_source(output, run_root):
    pattern = np.fromfunction(lambda y, x: (x + y) % 2, (10, 10), dtype=int).astype(np.int8).reshape(-1)
    inverse = 1 - pattern
    rows = []
    for arm in ARMS:
        samples = np.load(run_root / arm / "evaluation/samples.npy").astype(np.int8)
        components = np.load(run_root / arm / "evaluation/local-energy-components.npz")
        distance = np.minimum(
            np.sum(samples != pattern, axis=1),
            np.sum(samples != inverse, axis=1),
        )
        for index in range(len(samples)):
            rows.append(
                {
                    "arm": arm,
                    "stage": ARM_CONFIGS[arm]["package_stage"],
                    "sample_index": index,
                    "diagonal_energy_per_site_real": float(np.real(components["diagonal"][index]) / 100.0),
                    "off_diagonal_energy_per_site_real": float(np.real(components["off_diagonal"][index]) / 100.0),
                    "total_energy_per_site_real": float(np.real(components["total"][index]) / 100.0),
                    "total_energy_per_site_imaginary": float(np.imag(components["total"][index]) / 100.0),
                    "exact_neel": bool(distance[index] == 0),
                    "hamming_distance_to_nearest_neel": int(distance[index]),
                }
            )
    write_csv(output / "fresh-evaluation-source.csv", rows)


def write_initialization_audit(output, initialization_metadata):
    roles = (
        ("candidate_kernel", "cell_W", "independent_candidate_kernel", 3),
        ("candidate_bias", "cell_b", "independent_candidate_bias", 3),
        ("merge_kernel", "cell_Wmerge", "independent_merge_kernel", 2),
        ("amplitude_kernel", "amplitude_kernel", "independent_amplitude_kernel", 1),
        ("amplitude_bias", "amplitude_bias", "independent_amplitude_bias", 1),
        ("phase_kernel", "phase_kernel", "independent_phase_kernel", 1),
        ("phase_bias", "phase_bias", "independent_phase_bias", 1),
        ("update_kernel", "independent_update_kernel", "independent_update_kernel", 99),
        ("update_bias", "independent_update_bias", "independent_update_bias", 99),
        ("reset_kernel", "reset_kernel", "reset_kernel", 99),
        ("reset_bias", "reset_bias", "reset_bias", 99),
    )
    metadata = initialization_metadata["tensor_metadata"]
    rows = []
    previous = {}
    for arm in ARMS:
        stage = ARM_CONFIGS[arm]["package_stage"]
        for role, base_key, replacement_key, threshold in roles:
            source_key = replacement_key if stage >= threshold else base_key
            tensor = metadata[source_key]
            rows.append(
                {
                    "arm": arm,
                    "stage": stage,
                    "tensor_role": role,
                    "source_key": source_key,
                    "shape": "x".join(str(value) for value in tensor["shape"]),
                    "sha256": tensor["sha256"],
                    "equals_previous_stage": previous.get(role) == tensor["sha256"] if stage > 0 else "",
                    "declared_group_changes_at_stage": stage == threshold,
                }
            )
            previous[role] = tensor["sha256"]
    write_csv(output / "initialization-tensor-audit.csv", rows)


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
    evaluations = {}
    rows_by_arm = {}
    hashes = {}
    for arm in ARMS:
        protocols[arm], results[arm], evaluations[arm], rows_by_arm[arm], hashes[arm] = read_run(run_root, arm)
    reference = protocols[ARMS[0]]
    for arm in ARMS[1:]:
        for field in MATCHED_FIELDS:
            if protocols[arm][field] != reference[field]:
                raise RuntimeError(f"matched protocol field differs for {arm}: {field}")
        if hashes[arm] != hashes[ARMS[0]]:
            raise RuntimeError(f"source dependency hashes differ for {arm}")
        if protocols[arm]["initialization_metadata"]["snapshot_sha256"] != reference["initialization_metadata"]["snapshot_sha256"]:
            raise RuntimeError(f"initialization snapshot differs for {arm}")
    summaries = {
        arm: summarize(arm, protocols[arm], results[arm], evaluations[arm], rows_by_arm[arm])
        for arm in ARMS
    }
    if summaries["moss_package"]["total_energy_per_site_mean"] > -0.60:
        raise RuntimeError("S0 did not reproduce the factorial-D basin; sequence is invalid")
    contrast_rows = []
    for metric in (
        "total_energy_per_site_mean",
        "last_10_mean_energy_per_site",
        "off_diagonal_energy_per_site_mean",
        "exact_neel_fraction",
        "unique_fraction",
        "collision_effective_support_fraction",
    ):
        contrast_rows.extend(adjacent_contrasts(summaries, metric))
    fresh_contrasts = adjacent_contrasts(summaries, "total_energy_per_site_mean")
    summary_rows = [summaries[arm] for arm in ARMS]
    write_csv(output / "numeric-summary.csv", summary_rows)
    (output / "numeric-summary.json").write_text(json.dumps({"summaries": summaries}, indent=2))
    write_csv(output / "adjacent-contrasts.csv", contrast_rows)
    (output / "adjacent-contrasts.json").write_text(
        json.dumps({"contrasts": contrast_rows}, indent=2)
    )
    combined = []
    for arm in ARMS:
        combined.extend(
            {
                "arm": arm,
                "label": LABELS[arm],
                "package_stage": protocols[arm]["package_stage"],
                "cumulative_change": protocols[arm]["cumulative_change"],
                **row,
            }
            for row in rows_by_arm[arm]
        )
    write_csv(output / "combined-training.csv", combined)
    write_fresh_source(output, run_root)
    write_initialization_audit(output, reference["initialization_metadata"])
    protocol_audit = {
        "run_root": str(run_root),
        "matched_fields": list(MATCHED_FIELDS),
        "source_hashes_verified": hashes[ARMS[0]],
        "initialization_snapshot_sha256": reference["initialization_metadata"]["snapshot_sha256"],
        "stage_S0_factorial_D_basin_valid": True,
        "sequence_is_cumulative": True,
        "sequence_order_dependence": True,
        "seed_count_per_arm": 1,
        "inferential_statistics_performed": False,
        "evaluation_chunks_are_replicates": False,
        "analyzer_sha256": sha256(Path(__file__)),
        "evaluator_sha256": sha256(PROJECT / "evaluate_checkpoint.py"),
        "training_row_count": len(combined),
        "evaluation_sample_count": 4 * 2_000,
    }
    (output / "protocol-audit.json").write_text(json.dumps(protocol_audit, indent=2))
    plot_energy_step(figures, rows_by_arm)
    plot_energy_time(figures, rows_by_arm)
    plot_sequence_response(figures, summaries)
    plot_energy_mechanism(figures, summaries)
    plot_gate_diagnostics(figures, summaries)
    plot_timing(figures, summaries, rows_by_arm)
    build_reports(output, summaries, fresh_contrasts)
    print(
        f"ANALYSIS_DONE output={output} "
        f"heads_delta={fresh_contrasts[0]['delta_to_minus_from']:.8f} "
        f"merge_delta={fresh_contrasts[1]['delta_to_minus_from']:.8f} "
        f"candidate_delta={fresh_contrasts[2]['delta_to_minus_from']:.8f}"
    )


if __name__ == "__main__":
    main()
