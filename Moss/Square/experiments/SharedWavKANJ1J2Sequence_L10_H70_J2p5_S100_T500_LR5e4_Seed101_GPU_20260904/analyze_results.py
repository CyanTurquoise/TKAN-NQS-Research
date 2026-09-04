"""Validate and plot the J1-J2 shared-WavKAN sequence."""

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
EXPECTED_ARMS = (
    "original_moss_h70",
    "wavkan_candidate_W",
    "wavkan_update_Wg",
    "wavkan_carry_Wmerge",
)
ORIGINAL_ARM = "original_moss_h70"
VARIANT_ARMS = EXPECTED_ARMS[1:]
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
    "arms_are_independent_not_cumulative",
    "preserved_interface",
    "preserved_recurrence",
    "lattice_size_x",
    "lattice_size_y",
    "num_spins",
    "boundary_condition",
    "hamiltonian",
    "j1",
    "j2",
    "j2_over_j1",
    "j1_bonds",
    "j2_bonds",
    "num_bonds",
    "hamiltonian_change_from_parent",
    "legacy_train_dispatch_label",
    "hidden_units",
    "local_hilbert_size",
    "samples_per_step",
    "steps",
    "learning_rate",
    "learning_rate_schedule",
    "optimizer",
    "gradient_clip",
    "gradient_clip_semantics",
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
    "probability_clip_semantics",
    "chunk_size",
    "chunking_active",
    "near_parameter_matched_to_original",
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
    "original_moss_h70": "Original Moss",
    "wavkan_candidate_W": r"Shared WavKAN candidate $W$",
    "wavkan_update_Wg": r"Shared WavKAN update $W_g$",
    "wavkan_carry_Wmerge": r"Shared WavKAN carry $W_{merge}$",
}
SHORT_LABELS = {
    "original_moss_h70": "Original\nMoss",
    "wavkan_candidate_W": "Candidate\nshared",
    "wavkan_update_Wg": "Update\nshared",
    "wavkan_carry_Wmerge": "Carry\nshared",
}
COLORS = {
    "original_moss_h70": "#111827",
    "wavkan_candidate_W": "#D55E00",
    "wavkan_update_Wg": "#0072B2",
    "wavkan_carry_Wmerge": "#009E73",
}
CLASSICAL_PRODUCT_ENERGY_PER_SITE = -0.25
TAIL_START = 350
FIGURE_WIDTH_INCHES = 188.0 / 25.4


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
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_recorded_path(value, run_dir):
    path = Path(value)
    if path.is_absolute():
        return path
    candidates = (PROJECT / path, run_dir / path, Path.cwd() / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def verify_source_hashes(protocol, run_dir):
    dependencies = protocol.get("source_dependencies")
    if not isinstance(dependencies, dict) or not dependencies:
        raise RuntimeError(f"missing source dependency manifest in {run_dir}")
    verified = {}
    for name, record in dependencies.items():
        if not isinstance(record, dict) or "sha256" not in record:
            raise RuntimeError(f"invalid source dependency record for {name}")
        recorded_path = record.get("isolated_copy", record.get("path"))
        if not recorded_path:
            raise RuntimeError(f"source dependency {name} has no recorded path")
        current_path = resolve_recorded_path(recorded_path, run_dir)
        if not current_path.is_file():
            raise RuntimeError(f"missing recorded source dependency {name}: {current_path}")
        current_hash = sha256(current_path)
        if current_hash != record["sha256"]:
            raise RuntimeError(f"source hash mismatch for {name}")
        if record.get("byte_identical"):
            original = resolve_recorded_path(record["original"], run_dir)
            if not original.is_file() or sha256(original) != current_hash:
                raise RuntimeError(f"preserved original no longer matches {name}")
        verified[name] = {
            "path": str(current_path),
            "sha256": current_hash,
            "byte_identical": bool(record.get("byte_identical", False)),
            "intentionally_modified": bool(record.get("intentionally_modified", False)),
        }
    return verified


def required_config_value(config, key, arm):
    if key not in config:
        raise RuntimeError(f"protocol configuration for {arm} lacks {key}")
    return config[key]


def read_run(run_root, arm):
    run_dir = run_root / arm
    protocol_path = run_dir / "protocol.json"
    result_path = run_dir / "result.json"
    training_path = run_dir / "training.csv"
    initialization_path = run_dir / "initialization.json"
    for path in (protocol_path, result_path, training_path, initialization_path):
        if not path.is_file():
            raise RuntimeError(f"missing completed-run artifact: {path}")

    protocol = json.loads(protocol_path.read_text())
    result = json.loads(result_path.read_text())
    initialization = json.loads(initialization_path.read_text())
    if protocol.get("arm") != arm or result.get("arm") != arm:
        raise RuntimeError(f"arm identity mismatch in {run_dir}")
    for key, value in protocol.items():
        if result.get(key) != value:
            raise RuntimeError(f"protocol/result mismatch for {key} in {run_dir}")

    config = ARM_CONFIGS[arm]
    expected_count = required_config_value(config, "parameter_count", arm)
    if result.get("parameter_count") != expected_count:
        raise RuntimeError(f"unexpected parameter count for {arm}")
    if "hidden_units" in config and result.get("hidden_units") != config["hidden_units"]:
        raise RuntimeError(f"unexpected hidden width for {arm}")
    if "nontrainable_count" in config:
        if result.get("nontrainable_count") != config["nontrainable_count"]:
            raise RuntimeError(f"unexpected nontrainable count for {arm}")

    with training_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise RuntimeError(f"unexpected columns in {training_path}")
        rows = []
        for raw in reader:
            row = {field: float(raw[field]) for field in FIELDS}
            row["step"] = int(row["step"])
            rows.append(row)

    if len(rows) != STEPS or result.get("training_rows") != STEPS:
        raise RuntimeError(f"expected {STEPS} complete rows for {arm}")
    if [row["step"] for row in rows] != list(range(1, STEPS + 1)):
        raise RuntimeError(f"incomplete step sequence for {arm}")
    numeric = np.asarray([[row[field] for field in FIELDS[1:]] for row in rows])
    if not np.all(np.isfinite(numeric)):
        raise RuntimeError(f"non-finite training value for {arm}")

    seconds = np.asarray([row["step_seconds"] for row in rows], dtype=np.float64)
    cumulative = np.asarray(
        [row["cumulative_training_seconds"] for row in rows], dtype=np.float64
    )
    if np.any(seconds <= 0.0) or not np.all(np.diff(cumulative) > 0.0):
        raise RuntimeError(f"invalid timing sequence for {arm}")
    if not np.allclose(cumulative, np.cumsum(seconds), atol=1e-6, rtol=0.0):
        raise RuntimeError(f"cumulative timing mismatch for {arm}")
    recorded_seconds = result.get("recorded_step_seconds", result.get("training_seconds"))
    if recorded_seconds is None or not math.isclose(
        cumulative[-1], recorded_seconds, abs_tol=1e-5
    ):
        raise RuntimeError(f"recorded timing mismatch for {arm}")

    checkpoint_value = result.get("checkpoint_directory", result.get("checkpoint"))
    if not checkpoint_value:
        raise RuntimeError(f"missing checkpoint record for {arm}")
    checkpoint_path = resolve_recorded_path(checkpoint_value, run_dir)
    if checkpoint_path.is_dir():
        checkpoint_present = (checkpoint_path / "checkpoint").is_file() and bool(
            list(checkpoint_path.glob("ckpt-*.index"))
        )
    else:
        checkpoint_present = Path(str(checkpoint_path) + ".index").is_file()
    if not checkpoint_present:
        raise RuntimeError(f"missing final checkpoint for {arm}: {checkpoint_path}")

    if "trainable_variables" in result:
        counted = sum(item["parameters"] for item in result["trainable_variables"])
        if counted != result["parameter_count"]:
            raise RuntimeError(f"trainable-variable count mismatch for {arm}")

    hashes = verify_source_hashes(protocol, run_dir)
    return protocol, result, initialization, rows, hashes


def rolling(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def tail_slope(steps, energies):
    mask = steps >= TAIL_START
    return float(np.polyfit(steps[mask], energies[mask], 1)[0])


def summarize(arm, protocol, result, rows):
    steps = np.asarray([row["step"] for row in rows], dtype=np.float64)
    energies = np.asarray([row["energy_per_site"] for row in rows], dtype=np.float64)
    imaginary = np.asarray(
        [row["energy_imaginary_per_site"] for row in rows], dtype=np.float64
    )
    seconds = np.asarray([row["step_seconds"] for row in rows], dtype=np.float64)
    tail = energies[steps >= TAIL_START]
    return {
        "arm": arm,
        "label": LABELS[arm],
        "replacement": protocol.get("replacement", protocol.get("isolated_change", "none")),
        "hidden_units": protocol["hidden_units"],
        "parameter_count": result["parameter_count"],
        "nontrainable_count": result.get("nontrainable_count", 0),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "tail_350_500_mean_energy_per_site": float(np.mean(tail)),
        "tail_350_500_std_energy_per_site": float(np.std(tail, ddof=1)),
        "tail_350_500_span_energy_per_site": float(np.max(tail) - np.min(tail)),
        "tail_350_500_slope_per_step": tail_slope(steps, energies),
        "max_abs_imaginary_energy_per_site": float(np.max(np.abs(imaginary))),
        "recorded_training_seconds": float(np.sum(seconds)),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "post_trace_steps_per_second": float(1.0 / np.mean(seconds[1:])),
        "seed": protocol["seed"],
        "training_rows": len(rows),
    }


def direct_contrast(arm, summaries):
    reference = summaries[ORIGINAL_ARM]
    variant = summaries[arm]
    return {
        "comparison": f"{arm}_minus_{ORIGINAL_ARM}",
        "variant_arm": arm,
        "reference_arm": ORIGINAL_ARM,
        "comparison_scope": (
            "same H70 J1-J2(J2=0.5) protocol; one map replaced by per-output "
            "shared-scale/translation WavKAN; 140-parameter difference from original"
        ),
        "parameter_difference": variant["parameter_count"] - reference["parameter_count"],
        "parameter_ratio": variant["parameter_count"] / reference["parameter_count"],
        "final_energy_per_site_difference": (
            variant["final_energy_per_site"] - reference["final_energy_per_site"]
        ),
        "last_10_mean_energy_per_site_difference": (
            variant["last_10_mean_energy_per_site"]
            - reference["last_10_mean_energy_per_site"]
        ),
        "last_50_mean_energy_per_site_difference": (
            variant["last_50_mean_energy_per_site"]
            - reference["last_50_mean_energy_per_site"]
        ),
        "recorded_training_seconds_difference": (
            variant["recorded_training_seconds"]
            - reference["recorded_training_seconds"]
        ),
        "recorded_training_time_ratio": (
            variant["recorded_training_seconds"]
            / reference["recorded_training_seconds"]
        ),
        "post_trace_step_time_ratio": (
            variant["post_trace_mean_step_seconds"]
            / reference["post_trace_mean_step_seconds"]
        ),
    }


def verify_arm_protocols(protocols, initializations):
    reference = protocols[ORIGINAL_ARM]
    if reference["replacement"] is not None:
        raise RuntimeError("original Moss control declares a replacement")
    if reference["chunk_size"] is not None or reference["chunking_active"]:
        raise RuntimeError("original Moss control activated chunking")
    if reference["gradient_clip"] != [-10.0, 10.0]:
        raise RuntimeError("original Moss gradient clipping changed")
    if reference["probability_clip"] != [1e-10, 1.0]:
        raise RuntimeError("original Moss probability floor changed")
    if reference["j1"] != 1.0 or reference["j2"] != 0.5:
        raise RuntimeError("J1-J2 coupling changed")
    if reference["j1_bonds"] != 200 or reference["j2_bonds"] != 200:
        raise RuntimeError("J1-J2 bond count changed")
    if reference["num_bonds"] != 400:
        raise RuntimeError("total J1-J2 bond count changed")
    if reference["connected_configurations_per_step"] != 40_000:
        raise RuntimeError("J1-J2 connected-state batch changed")

    reference_metadata = reference.get("initialization_metadata")
    if not isinstance(reference_metadata, dict):
        raise RuntimeError("original Moss initialization metadata is missing")
    reference_initialization = initializations[ORIGINAL_ARM]
    reference_retained = reference_initialization.get("retained_tensor_sha256")
    if not isinstance(reference_retained, dict) or not reference_retained:
        raise RuntimeError("original Moss retained-tensor hashes are missing")

    for arm in VARIANT_ARMS:
        protocol = protocols[arm]
        config = ARM_CONFIGS[arm]
        if protocol["replacement"] != config["replacement"]:
            raise RuntimeError(f"replacement identity mismatch for {arm}")
        if protocol["wavelet_family"] != "real_morlet":
            raise RuntimeError(f"wavelet family changed for {arm}")
        if protocol["wavelets_per_edge"] != 1 or protocol["morlet_omega0"] != 5.0:
            raise RuntimeError(f"wavelet configuration changed for {arm}")
        if protocol["wavelet_parameter_sharing"] != (
            "one trainable scale and translation per output, shared across all input edges"
        ):
            raise RuntimeError(f"wavelet sharing contract changed for {arm}")
        if not protocol["wavelet_amplitudes_per_edge"]:
            raise RuntimeError(f"per-edge amplitudes are disabled for {arm}")
        if protocol["parameter_difference_from_original"] != 140:
            raise RuntimeError(f"parameter-match delta changed for {arm}")
        if protocol["parameter_count"] != 60_484:
            raise RuntimeError(f"shared-WavKAN parameter count changed for {arm}")
        if any(
            (
                protocol["wavelet_output_bias"],
                protocol["wavelet_batch_normalization"],
                protocol["wavelet_base_path"],
                protocol["wavelet_defensive_epsilon"],
                protocol["wavelet_clipping_or_repair"],
            )
        ):
            raise RuntimeError(f"undeclared WavKAN mechanism enabled for {arm}")
        metadata = protocol.get("initialization_metadata")
        initialization = initializations[arm]
        if not isinstance(metadata, dict) or not isinstance(initialization, dict):
            raise RuntimeError(f"initialization metadata is missing for {arm}")
        for field in ("snapshot_sha256", "manifest_sha256"):
            if metadata.get(field) != reference_metadata.get(field):
                raise RuntimeError(f"canonical initialization {field} differs for {arm}")
            if initialization.get(field) != metadata.get(field):
                raise RuntimeError(f"run initialization {field} differs for {arm}")
        retained = initialization.get("retained_tensor_sha256")
        if not isinstance(retained, dict) or not retained:
            raise RuntimeError(f"retained-tensor hashes are missing for {arm}")
        for name, tensor_hash in retained.items():
            if reference_retained.get(name) != tensor_hash:
                raise RuntimeError(f"retained tensor {name} differs for {arm}")


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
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
        CLASSICAL_PRODUCT_ENERGY_PER_SITE,
        color="#8B1E3F",
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        alpha=0.85,
        label=r"Classical Néel/stripe, $E/N=-0.25$" if label else None,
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
    fig, ax = plt.subplots(
        figsize=(FIGURE_WIDTH_INCHES, 4.2), constrained_layout=True
    )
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
            linewidth=1.7,
            label=LABELS[arm],
        )
    add_neel_line(ax, label=True)
    ax.set_xlim(1, STEPS)
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel(r"Energy per site, $E/N$")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="best", ncol=2)
    save_figure(fig, figures / "figure-01-energy-per-site-vs-step")


def plot_energy_time(figures, runs):
    fig, ax = plt.subplots(
        figsize=(FIGURE_WIDTH_INCHES, 4.2), constrained_layout=True
    )
    for arm in ARMS:
        rows = runs[arm]
        seconds = np.asarray([row["cumulative_training_seconds"] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        ax.plot(seconds, energy, color=COLORS[arm], alpha=0.10, linewidth=0.55)
        ax.plot(
            seconds[9:],
            rolling(energy),
            color=COLORS[arm],
            linewidth=1.7,
            label=LABELS[arm],
        )
    add_neel_line(ax, label=True)
    ax.set_xlim(left=0.0)
    ax.set_xlabel("Cumulative recorded training time (s; tracing included)")
    ax.set_ylabel(r"Energy per site, $E/N$")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="best", ncol=2)
    save_figure(fig, figures / "figure-02-energy-per-site-vs-time")


def plot_full_tail(figures, runs):
    fig, (full_ax, tail_ax) = plt.subplots(
        1,
        2,
        figsize=(FIGURE_WIDTH_INCHES, 3.5),
        constrained_layout=True,
    )
    tail_values = [CLASSICAL_PRODUCT_ENERGY_PER_SITE]
    for arm in ARMS:
        rows = runs[arm]
        steps = np.asarray([row["step"] for row in rows])
        moving = rolling(np.asarray([row["energy_per_site"] for row in rows]))
        full_ax.plot(
            steps[9:], moving, color=COLORS[arm], linewidth=1.55, label=LABELS[arm]
        )
        mask = steps[9:] >= TAIL_START
        tail_ax.plot(
            steps[9:][mask], moving[mask], color=COLORS[arm], linewidth=1.55
        )
        tail_values.extend(moving[mask].tolist())
    for ax in (full_ax, tail_ax):
        add_neel_line(ax)
        ax.grid(True, alpha=0.20)
        ax.set_xlabel("Training step")
    full_ax.set_xlim(10, STEPS)
    full_ax.set_ylabel(r"Trailing-10 mean $E/N$")
    full_ax.legend(loc="best", fontsize=6.2)
    tail_ax.set_xlim(TAIL_START, STEPS)
    span = max(tail_values) - min(tail_values)
    padding = max(0.005, 0.08 * span)
    tail_ax.set_ylim(min(tail_values) - padding, max(tail_values) + padding)
    panel_label(full_ax, "a")
    panel_label(tail_ax, "b")
    save_figure(fig, figures / "figure-03-energy-full-and-tail")


def plot_timing(figures, runs, summaries):
    fig, (curve_ax, total_ax) = plt.subplots(
        1,
        2,
        figsize=(FIGURE_WIDTH_INCHES, 3.5),
        constrained_layout=True,
    )
    for arm in ARMS:
        steps = np.asarray([row["step"] for row in runs[arm]])
        seconds = np.asarray([row["step_seconds"] for row in runs[arm]])
        curve_ax.plot(
            steps, seconds, color=COLORS[arm], linewidth=0.80, label=LABELS[arm]
        )
    curve_ax.set_yscale("log")
    curve_ax.set_xlim(1, STEPS)
    curve_ax.set_xlabel("Training step")
    curve_ax.set_ylabel("Step time (s; log scale)")
    curve_ax.grid(True, which="both", alpha=0.20)
    curve_ax.legend(loc="best", fontsize=5.8)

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
            fontsize=5.8,
        )
    total_ax.set_ylim(top=max(totals) * 1.20)
    panel_label(curve_ax, "a")
    panel_label(total_ax, "b")
    save_figure(fig, figures / "figure-04-training-time")


def plot_budget_outcome(figures, summaries):
    fig, (parameter_ax, energy_ax) = plt.subplots(
        1,
        2,
        figsize=(FIGURE_WIDTH_INCHES, 3.5),
        constrained_layout=True,
    )
    positions = np.arange(len(ARMS))
    counts = [summaries[arm]["parameter_count"] for arm in ARMS]
    energies = [summaries[arm]["last_10_mean_energy_per_site"] for arm in ARMS]
    colors = [COLORS[arm] for arm in ARMS]
    parameter_ax.bar(positions, np.asarray(counts) / 1000.0, color=colors, width=0.66)
    parameter_ax.axhline(
        summaries[ORIGINAL_ARM]["parameter_count"] / 1000.0,
        color=COLORS[ORIGINAL_ARM],
        linestyle=(0, (3, 3)),
        linewidth=0.9,
    )
    parameter_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    parameter_ax.set_ylabel("Trainable parameters (thousands)")
    parameter_ax.grid(axis="y", alpha=0.20)
    for index, count in enumerate(counts):
        parameter_ax.text(
            index, count / 1000.0, f"{count:,}", ha="center", va="bottom", fontsize=5.8
        )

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
            fontsize=5.8,
        )
    panel_label(parameter_ax, "a")
    panel_label(energy_ax, "b")
    save_figure(fig, figures / "figure-05-parameter-budget-and-outcome")


def build_reports(output, summaries, contrasts):
    report = """# J1-J2 shared-WavKAN parameter-matched sequence: validated result

## Scope

This comparison keeps the periodic H70 Moss model and training protocol fixed,
changes the VMC Hamiltonian to the square J1-J2 model with J1=1 and J2=0.5,
and replaces exactly one recurrent affine map per shared-WavKAN arm. Both
diagonal directions are included, giving 200 J1 and 200 J2 bonds. The three
replacements are independent, not cumulative. Negative energy differences
relative to original Moss are better.

## Training summary

| Arm | Parameters | Final E/N | Best E/N (step) | Last-10 E/N | Last-50 E/N | Recorded time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for arm in ARMS:
        row = summaries[arm]
        report += (
            f"| {LABELS[arm]} | {row['parameter_count']:,} | "
            f"{row['final_energy_per_site']:.8f} | "
            f"{row['best_energy_per_site']:.8f} ({row['best_energy_step']}) | "
            f"{row['last_10_mean_energy_per_site']:.8f} | "
            f"{row['last_50_mean_energy_per_site']:.8f} | "
            f"{row['recorded_training_seconds']:.2f} s |\n"
        )
    report += """

## Direct contrasts to original Moss

| Replacement | Delta last-10 E/N | Delta last-50 E/N | Parameter ratio | Time ratio |
| --- | ---: | ---: | ---: | ---: |
"""
    for row in contrasts:
        report += (
            f"| {LABELS[row['variant_arm']]} | "
            f"{row['last_10_mean_energy_per_site_difference']:+.8f} | "
            f"{row['last_50_mean_energy_per_site_difference']:+.8f} | "
            f"{row['parameter_ratio']:.3f}x | "
            f"{row['recorded_training_time_ratio']:.3f}x |\n"
        )
    report += """

## Evidence boundary

This is one training seed per arm under a finite 500-update budget. Training rows
are correlated optimizer states, not independent replicates. Within-step error
bands describe Monte Carlo uncertainty for that update and are not between-seed
confidence intervals. Each shared-WavKAN arm has 60,484 trainables versus
60,344 for original Moss, a 140-parameter (0.232%) difference. This removes the
large count confound from the preceding full per-edge experiment, but the tied
scale/translation map is a constrained WavKAN derivative. No independent
post-checkpoint evaluation is included in this analysis. At J2/J1=0.5 the
classical Néel and stripe product states both have E/N=-0.25; this is only a
visual reference, not the quantum ground-state energy.
"""
    (output / "analysis-report.md").write_text(report)

    stats = """# Statistics appendix

- Independent training seeds per arm: 1 (`seed=101`).
- Training rows per arm: 500, retained without filtering.
- Hero smoothing: trailing-10 arithmetic mean for visualization and summary.
- Tail window: steps 350 through 500 inclusive.
- Error bands: within-step local-energy standard error, `std/sqrt(100)`.
- No p-values or between-seed confidence intervals are reported.
- Lower energy per site is better; non-finite trajectories invalidate an arm.
- The energy in row `k` was sampled before optimizer update `k`.
- Hamiltonian: periodic square J1-J2 with J1=1, J2=0.5, 400 total bonds.
- Classical product-state reference: E/N=-0.25 for both Néel and stripe order.
"""
    (output / "stats-appendix.md").write_text(stats)

    catalog = """# Figure catalog

1. `figure-01-energy-per-site-vs-step`: every unfiltered row, within-step SEM,
   and trailing-10 means versus optimizer step.
2. `figure-02-energy-per-site-vs-time`: the same trajectories versus cumulative
   recorded time, including first-step tracing.
3. `figure-03-energy-full-and-tail`: full and steps 350--500 trailing-10 views.
4. `figure-04-training-time`: all per-step times plus total recorded-time bars.
5. `figure-05-parameter-budget-and-outcome`: trainable counts and last-10 means.

Every figure includes original Moss and all three independent shared-WavKAN arms, uses
all relevant rows, and is exported as editable SVG/PDF plus 600-dpi PNG/TIFF.
"""
    (output / "figure-catalog.md").write_text(catalog)


def main():
    args = parse_args()
    if tuple(ARMS) != EXPECTED_ARMS:
        raise RuntimeError(f"unexpected arm order: {ARMS}")
    if STEPS != 500:
        raise RuntimeError(f"this analyzer requires 500 steps, found {STEPS}")
    configure_matplotlib()
    run_root = args.run_root.resolve()
    output = (args.output or (run_root / "analysis")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    figures = output / "figures"
    figures.mkdir()

    protocols = {}
    results = {}
    initializations = {}
    runs = {}
    hashes = {}
    for arm in ARMS:
        (
            protocols[arm],
            results[arm],
            initializations[arm],
            runs[arm],
            hashes[arm],
        ) = read_run(run_root, arm)

    reference = protocols[ORIGINAL_ARM]
    for arm in VARIANT_ARMS:
        for field in MATCHED_PROTOCOL_FIELDS:
            if field not in reference or field not in protocols[arm]:
                raise RuntimeError(f"matched protocol field {field} is missing for {arm}")
            if protocols[arm][field] != reference[field]:
                raise RuntimeError(f"matched protocol field {field} differs for {arm}")
    verify_arm_protocols(protocols, initializations)

    summaries = {
        arm: summarize(arm, protocols[arm], results[arm], runs[arm]) for arm in ARMS
    }
    contrasts = [direct_contrast(arm, summaries) for arm in VARIANT_ARMS]

    combined = []
    for arm in ARMS:
        prefix = {
            "arm": arm,
            "label": LABELS[arm],
            "replacement": summaries[arm]["replacement"],
            "hidden_units": summaries[arm]["hidden_units"],
            "parameter_count": summaries[arm]["parameter_count"],
        }
        combined.extend({**prefix, **row} for row in runs[arm])
    write_csv(output / "combined-training.csv", combined)
    write_csv(output / "numeric-summary.csv", [summaries[arm] for arm in ARMS])
    write_csv(output / "direct-to-original-contrasts.csv", contrasts)
    (output / "numeric-summary.json").write_text(
        json.dumps({"summaries": summaries}, indent=2) + "\n"
    )
    (output / "direct-to-original-contrasts.json").write_text(
        json.dumps({"contrasts": contrasts}, indent=2) + "\n"
    )
    (output / "source-hashes.json").write_text(
        json.dumps(hashes, indent=2) + "\n"
    )
    protocol_audit = {
        "run_root": str(run_root),
        "arm_order": list(ARMS),
        "comparison_design": (
            "J1-J2(J2=0.5) fresh original plus three independent "
            "near-parameter-matched shared-WavKAN single-map replacements"
        ),
        "matched_fields": list(MATCHED_PROTOCOL_FIELDS),
        "rows_per_arm": STEPS,
        "total_training_rows": len(combined),
        "source_hashes_verified": True,
        "retained_initialization_pairing_verified": True,
        "chunking_active": False,
        "seed_count_per_arm": 1,
        "inferential_statistics_performed": False,
        "independent_post_checkpoint_evaluation": False,
        "analyzer_sha256": sha256(Path(__file__)),
    }
    (output / "protocol-audit.json").write_text(
        json.dumps(protocol_audit, indent=2) + "\n"
    )
    (output / "protocol-comparison.json").write_text(
        json.dumps(protocol_audit, indent=2) + "\n"
    )

    plot_energy_step(figures, runs, protocols)
    plot_energy_time(figures, runs)
    plot_full_tail(figures, runs)
    plot_timing(figures, runs, summaries)
    plot_budget_outcome(figures, summaries)
    build_reports(output, summaries, contrasts)
    print(
        f"ANALYSIS_DONE output={output} rows={len(combined)} "
        + " ".join(
            f"{arm}_last10={summaries[arm]['last_10_mean_energy_per_site']:.8f}"
            for arm in ARMS
        )
    )


if __name__ == "__main__":
    main()
