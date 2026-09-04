"""Audit and plot the paired three-seed J1-J2 Moss/WavKAN experiment."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from protocol import (
    ARMS,
    ARM_CONFIGS,
    ORIGINAL_MOSS,
    ORIGINAL_STEPS,
    SEEDS,
    WAVKAN_STEPS,
    steps_for_arm,
)


PROJECT = Path(__file__).resolve().parent
MATCHED_STEP = WAVKAN_STEPS
ROLLING_WINDOW = 10
TAIL_POINTS = 200
CLASSICAL_PRODUCT_ENERGY_PER_SITE = -0.25
FIGURE_WIDTH_MM = 188.0
FIGURE_WIDTH_INCHES = FIGURE_WIDTH_MM / 25.4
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
    ORIGINAL_MOSS: "Original Moss",
    "wavkan_candidate_W": r"Shared WavKAN candidate $W$",
    "wavkan_update_Wg": r"Shared WavKAN update $W_g$",
    "wavkan_carry_Wmerge": r"Shared WavKAN carry $W_{merge}$",
}
SHORT_LABELS = {
    ORIGINAL_MOSS: "Original\nMoss",
    "wavkan_candidate_W": "Candidate\nshared",
    "wavkan_update_Wg": "Update\nshared",
    "wavkan_carry_Wmerge": "Carry\nshared",
}
COLORS = {
    ORIGINAL_MOSS: "#111827",
    "wavkan_candidate_W": "#D95F02",
    "wavkan_update_Wg": "#0072B2",
    "wavkan_carry_Wmerge": "#009E73",
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "legend.fontsize": 6.0,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def resolve_recorded_path(value, run_root):
    path = Path(value)
    if path.is_absolute():
        return path
    candidates = (PROJECT / path, run_root / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def verify_source_hashes(protocol, run_root):
    verified = {}
    for name, record in protocol["source_dependencies"].items():
        value = record.get("isolated_copy", record.get("path"))
        path = resolve_recorded_path(value, run_root)
        if not path.is_file():
            raise RuntimeError(f"missing recorded source for {name}: {path}")
        actual = sha256(path)
        if actual != record["sha256"]:
            raise RuntimeError(f"source hash changed for {name}")
        verified[name] = {"path": str(path), "sha256": actual}
    return verified


def load_training(path, expected_steps):
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise RuntimeError(f"unexpected columns in {path}")
        rows = []
        for raw in reader:
            row = {field: float(raw[field]) for field in FIELDS}
            row["step"] = int(row["step"])
            rows.append(row)
    if len(rows) != expected_steps:
        raise RuntimeError(
            f"expected {expected_steps} rows in {path}, found {len(rows)}"
        )
    if [row["step"] for row in rows] != list(range(1, expected_steps + 1)):
        raise RuntimeError(f"non-contiguous step sequence in {path}")
    numeric = np.asarray([[row[field] for field in FIELDS[1:]] for row in rows])
    if not np.all(np.isfinite(numeric)):
        raise RuntimeError(f"non-finite value in {path}")
    seconds = np.asarray([row["step_seconds"] for row in rows])
    cumulative = np.asarray([row["cumulative_training_seconds"] for row in rows])
    if np.any(seconds <= 0.0):
        raise RuntimeError(f"non-positive timing value in {path}")
    if not np.allclose(cumulative, np.cumsum(seconds), atol=1e-5, rtol=0.0):
        raise RuntimeError(f"cumulative timing mismatch in {path}")
    return rows


def checkpoint_exists(result, expected_steps, run_root):
    checkpoint = resolve_recorded_path(result["checkpoint_directory"], run_root)
    save_number = expected_steps // 100
    return (
        checkpoint.is_dir()
        and (checkpoint / "checkpoint").is_file()
        and (checkpoint / f"ckpt-{save_number}.index").is_file()
    )


def load_run(run_root, seed, arm):
    run_dir = run_root / f"seed_{seed}" / arm
    required = ("protocol.json", "result.json", "initialization.json", "training.csv")
    for filename in required:
        if not (run_dir / filename).is_file():
            raise RuntimeError(f"missing {run_dir / filename}")
    protocol = read_json(run_dir / "protocol.json")
    result = read_json(run_dir / "result.json")
    initialization = read_json(run_dir / "initialization.json")
    expected_steps = steps_for_arm(arm)
    if protocol["seed"] != seed or result["seed"] != seed:
        raise RuntimeError(f"seed identity mismatch for seed={seed}, arm={arm}")
    if protocol["arm"] != arm or result["arm"] != arm:
        raise RuntimeError(f"arm identity mismatch for seed={seed}, arm={arm}")
    if protocol["steps"] != expected_steps or result["steps"] != expected_steps:
        raise RuntimeError(f"step budget mismatch for seed={seed}, arm={arm}")
    if protocol["chunk_size"] is not None or protocol["chunking_active"]:
        raise RuntimeError(f"chunking activated for seed={seed}, arm={arm}")
    if protocol["j1"] != 1.0 or protocol["j2"] != 0.5:
        raise RuntimeError(f"J1-J2 coupling mismatch for seed={seed}, arm={arm}")
    if protocol["num_bonds"] != 400:
        raise RuntimeError(f"bond count mismatch for seed={seed}, arm={arm}")
    if result["parameter_count"] != ARM_CONFIGS[arm]["parameter_count"]:
        raise RuntimeError(f"parameter count mismatch for seed={seed}, arm={arm}")
    rows = load_training(run_dir / "training.csv", expected_steps)
    if result["training_rows"] != expected_steps:
        raise RuntimeError(f"result row count mismatch for seed={seed}, arm={arm}")
    if not checkpoint_exists(result, expected_steps, run_root):
        raise RuntimeError(f"final checkpoint missing for seed={seed}, arm={arm}")
    if not math.isclose(
        rows[-1]["cumulative_training_seconds"],
        result["recorded_step_seconds"],
        abs_tol=1e-5,
    ):
        raise RuntimeError(f"recorded time mismatch for seed={seed}, arm={arm}")
    hashes = verify_source_hashes(protocol, run_root)
    return {
        "run_dir": run_dir,
        "protocol": protocol,
        "result": result,
        "initialization": initialization,
        "rows": rows,
        "hashes": hashes,
    }


def verify_seed_pairing(seed, records):
    reference = records[ORIGINAL_MOSS]
    reference_init = reference["initialization"]
    reference_protocol = reference["protocol"]
    reference_hashes = reference_init["retained_tensor_sha256"]
    snapshot_hash = reference_init["snapshot_sha256"]
    invariant_fields = (
        "seed_set",
        "seed_selection_method",
        "same_seed_used_for_all_models",
        "lattice_size_x",
        "lattice_size_y",
        "num_spins",
        "boundary_condition",
        "hamiltonian",
        "j1",
        "j2",
        "j1_bonds",
        "j2_bonds",
        "num_bonds",
        "hidden_units",
        "samples_per_step",
        "original_steps",
        "wavkan_steps",
        "learning_rate",
        "optimizer",
        "gradient_clip",
        "probability_clip",
        "chunk_size",
        "chunking_active",
        "use_complex",
        "apply_marshall_sign",
        "h_symmetries_u1",
        "l_symmetries_c4v",
        "spin_parity",
        "annealing",
        "temperature",
        "tensorflow_version",
        "tf_use_legacy_keras",
        "cuda_visible_devices",
    )
    for arm in ARMS:
        record = records[arm]
        protocol = record["protocol"]
        initialization = record["initialization"]
        if initialization["seed"] != seed:
            raise RuntimeError(f"initialization seed mismatch for seed={seed}, arm={arm}")
        if initialization["snapshot_sha256"] != snapshot_hash:
            raise RuntimeError(f"snapshot mismatch for seed={seed}, arm={arm}")
        for field in invariant_fields:
            if protocol[field] != reference_protocol[field]:
                raise RuntimeError(f"protocol field {field} differs for seed={seed}")
        for name, value in initialization["retained_tensor_sha256"].items():
            if reference_hashes.get(name) != value:
                raise RuntimeError(
                    f"retained tensor {name} differs for seed={seed}, arm={arm}"
                )

    candidate = records["wavkan_candidate_W"]["initialization"]
    update = records["wavkan_update_Wg"]["initialization"]
    if candidate["wavkan_tensor_sha256"] != update["wavkan_tensor_sha256"]:
        raise RuntimeError(f"candidate/update WavKAN initialization differs at seed {seed}")
    scale_hashes = {
        records[arm]["initialization"]["wavkan_tensor_sha256"]["scale"]
        for arm in ARMS[1:]
    }
    translation_hashes = {
        records[arm]["initialization"]["wavkan_tensor_sha256"]["translation"]
        for arm in ARMS[1:]
    }
    if len(scale_hashes) != 1 or len(translation_hashes) != 1:
        raise RuntimeError(f"shared scale/translation start differs at seed {seed}")


def rolling(values, window=ROLLING_WINDOW):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def tail_slope(steps, values):
    return float(np.polyfit(steps, values, 1)[0])


def summarize(seed, arm, record):
    rows = record["rows"]
    steps = np.asarray([row["step"] for row in rows], dtype=np.float64)
    energies = np.asarray([row["energy_per_site"] for row in rows], dtype=np.float64)
    imaginary = np.asarray(
        [row["energy_imaginary_per_site"] for row in rows], dtype=np.float64
    )
    seconds = np.asarray([row["step_seconds"] for row in rows], dtype=np.float64)
    matched = energies[:MATCHED_STEP]
    tail_count = min(TAIL_POINTS, len(energies))
    tail = energies[-tail_count:]
    tail_steps = steps[-tail_count:]
    return {
        "seed": seed,
        "arm": arm,
        "label": LABELS[arm],
        "steps": len(rows),
        "parameter_count": record["result"]["parameter_count"],
        "first_energy_per_site": float(energies[0]),
        "step_500_energy_per_site": float(energies[MATCHED_STEP - 1]),
        "matched_500_last_10_mean_energy_per_site": float(np.mean(matched[-10:])),
        "matched_500_last_50_mean_energy_per_site": float(np.mean(matched[-50:])),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "endpoint_last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "endpoint_last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "endpoint_tail_mean_energy_per_site": float(np.mean(tail)),
        "endpoint_tail_std_energy_per_site": float(np.std(tail, ddof=1)),
        "endpoint_tail_span_energy_per_site": float(np.ptp(tail)),
        "endpoint_tail_slope_per_step": tail_slope(tail_steps, tail),
        "max_abs_imaginary_energy_per_site": float(np.max(np.abs(imaginary))),
        "recorded_training_seconds": float(np.sum(seconds)),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "training_rows": len(rows),
    }


def build_contrasts(seed, summaries):
    original = summaries[ORIGINAL_MOSS]
    rows = []
    for arm in ARMS[1:]:
        variant = summaries[arm]
        rows.append(
            {
                "seed": seed,
                "variant_arm": arm,
                "parameter_difference": (
                    variant["parameter_count"] - original["parameter_count"]
                ),
                "matched_500_last_10_difference": (
                    variant["matched_500_last_10_mean_energy_per_site"]
                    - original["matched_500_last_10_mean_energy_per_site"]
                ),
                "matched_500_last_50_difference": (
                    variant["matched_500_last_50_mean_energy_per_site"]
                    - original["matched_500_last_50_mean_energy_per_site"]
                ),
                "requested_endpoint_last_10_difference": (
                    variant["endpoint_last_10_mean_energy_per_site"]
                    - original["endpoint_last_10_mean_energy_per_site"]
                ),
                "requested_endpoint_definition": (
                    "WavKAN step-500 last-10 minus original-Moss step-2000 last-10"
                ),
                "recorded_training_time_ratio": (
                    variant["recorded_training_seconds"]
                    / original["recorded_training_seconds"]
                ),
                "post_trace_step_time_ratio": (
                    variant["post_trace_mean_step_seconds"]
                    / original["post_trace_mean_step_seconds"]
                ),
            }
        )
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"cannot write empty table {path}")
    with Path(path).open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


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


def add_reference(ax, label=False):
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


def energy_arrays(record):
    rows = record["rows"]
    return (
        np.asarray([row["step"] for row in rows]),
        np.asarray([row["energy_per_site"] for row in rows]),
        np.asarray([row["energy_std_per_site"] for row in rows]),
    )


def plot_seed_energy_step(figures, seed, records):
    fig, ax = plt.subplots(
        figsize=(FIGURE_WIDTH_INCHES, 4.2), constrained_layout=True
    )
    for arm in ARMS:
        steps, energy, std = energy_arrays(records[arm])
        sem = std / math.sqrt(records[arm]["protocol"]["samples_per_step"])
        ax.fill_between(
            steps, energy - sem, energy + sem, color=COLORS[arm], alpha=0.03,
            linewidth=0,
        )
        ax.plot(steps, energy, color=COLORS[arm], alpha=0.08, linewidth=0.45)
        ax.plot(
            steps[ROLLING_WINDOW - 1 :],
            rolling(energy),
            color=COLORS[arm],
            linewidth=1.55,
            label=f"{LABELS[arm]} ({len(steps)} steps)",
        )
    add_reference(ax, label=True)
    ax.axvline(MATCHED_STEP, color="#6B7280", linestyle=(0, (2, 3)), linewidth=0.8)
    ax.text(
        MATCHED_STEP + 18,
        ax.get_ylim()[1],
        "matched comparison ends",
        fontsize=5.8,
        color="#4B5563",
        va="top",
    )
    ax.set_xlim(1, ORIGINAL_STEPS)
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel(r"Energy per site, $E/N$")
    ax.set_title(f"Seed {seed}: requested mixed training budgets")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="best", ncol=2)
    save_figure(fig, figures / "figure-01-energy-per-site-vs-step")


def plot_seed_energy_time(figures, seed, records):
    fig, ax = plt.subplots(
        figsize=(FIGURE_WIDTH_INCHES, 4.2), constrained_layout=True
    )
    for arm in ARMS:
        rows = records[arm]["rows"]
        seconds = np.asarray([row["cumulative_training_seconds"] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        ax.plot(seconds, energy, color=COLORS[arm], alpha=0.08, linewidth=0.45)
        ax.plot(
            seconds[ROLLING_WINDOW - 1 :],
            rolling(energy),
            color=COLORS[arm],
            linewidth=1.55,
            label=LABELS[arm],
        )
    add_reference(ax, label=True)
    ax.set_xlim(left=0.0)
    ax.set_xlabel("Cumulative recorded training time (s; tracing included)")
    ax.set_ylabel(r"Energy per site, $E/N$")
    ax.set_title(f"Seed {seed}: energy versus recorded compute time")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="best", ncol=2)
    save_figure(fig, figures / "figure-02-energy-per-site-vs-time")


def plot_seed_matched_and_tail(figures, seed, records):
    fig, (matched_ax, tail_ax) = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH_INCHES, 3.5), constrained_layout=True
    )
    for arm in ARMS:
        steps, energy, _ = energy_arrays(records[arm])
        matched_energy = energy[:MATCHED_STEP]
        matched_ax.plot(
            steps[ROLLING_WINDOW - 1 : MATCHED_STEP],
            rolling(matched_energy),
            color=COLORS[arm],
            linewidth=1.45,
            label=LABELS[arm],
        )
        moving = rolling(energy)
        moving_steps = steps[ROLLING_WINDOW - 1 :]
        count = min(TAIL_POINTS, len(moving))
        relative = moving_steps[-count:] - steps[-1]
        tail_ax.plot(
            relative,
            moving[-count:],
            color=COLORS[arm],
            linewidth=1.45,
            label=LABELS[arm],
        )
    for ax in (matched_ax, tail_ax):
        add_reference(ax)
        ax.grid(True, alpha=0.20)
    matched_ax.set_xlim(ROLLING_WINDOW, MATCHED_STEP)
    matched_ax.set_xlabel("Matched training step")
    matched_ax.set_ylabel(r"Trailing-10 mean $E/N$")
    matched_ax.legend(loc="best", fontsize=5.6)
    tail_ax.set_xlim(-TAIL_POINTS, 0)
    tail_ax.set_xlabel("Updates relative to each arm endpoint")
    tail_ax.set_ylabel(r"Trailing-10 mean $E/N$")
    tail_ax.text(
        0.98,
        0.03,
        "Original endpoint: 2000\nWavKAN endpoints: 500",
        transform=tail_ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.6,
        color="#4B5563",
    )
    panel_label(matched_ax, "a")
    panel_label(tail_ax, "b")
    fig.suptitle(f"Seed {seed}: matched prefix and endpoint stability", fontsize=7)
    save_figure(fig, figures / "figure-03-matched-prefix-and-endpoint-tail")


def plot_seed_timing(figures, seed, records, summaries):
    fig, (curve_ax, total_ax) = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH_INCHES, 3.5), constrained_layout=True
    )
    for arm in ARMS:
        rows = records[arm]["rows"]
        steps = np.asarray([row["step"] for row in rows])
        seconds = np.asarray([row["step_seconds"] for row in rows])
        if np.any(seconds <= 0.0):
            raise RuntimeError("log timing plot requires strictly positive seconds")
        curve_ax.plot(
            steps, seconds, color=COLORS[arm], linewidth=0.65, label=LABELS[arm]
        )
    curve_ax.set_yscale("log")
    curve_ax.set_xlim(1, ORIGINAL_STEPS)
    curve_ax.set_xlabel("Training step")
    curve_ax.set_ylabel("Step time (s; log scale)")
    curve_ax.grid(True, which="both", alpha=0.20)
    curve_ax.legend(loc="best", fontsize=5.6)

    positions = np.arange(len(ARMS))
    totals = [summaries[arm]["recorded_training_seconds"] for arm in ARMS]
    bars = total_ax.bar(
        positions, totals, width=0.66, color=[COLORS[arm] for arm in ARMS]
    )
    total_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    total_ax.set_ylabel("Recorded training time (s)")
    total_ax.grid(axis="y", alpha=0.20)
    for arm, bar, total in zip(ARMS, bars, totals):
        median = summaries[arm]["post_trace_median_step_seconds"]
        total_ax.text(
            bar.get_x() + bar.get_width() / 2,
            total,
            f"{total:.0f}s\n({median:.3f}s/step)",
            ha="center",
            va="bottom",
            fontsize=5.6,
        )
    total_ax.set_ylim(top=max(totals) * 1.22)
    panel_label(curve_ax, "a")
    panel_label(total_ax, "b")
    fig.suptitle(f"Seed {seed}: recorded runtime", fontsize=7)
    save_figure(fig, figures / "figure-04-training-time")


def plot_seed_budget_outcome(figures, seed, summaries):
    fig, (parameter_ax, energy_ax) = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH_INCHES, 3.5), constrained_layout=True
    )
    positions = np.arange(len(ARMS))
    counts = [summaries[arm]["parameter_count"] for arm in ARMS]
    colors = [COLORS[arm] for arm in ARMS]
    parameter_ax.bar(positions, np.asarray(counts) / 1000.0, color=colors, width=0.66)
    parameter_ax.axhline(
        summaries[ORIGINAL_MOSS]["parameter_count"] / 1000.0,
        color=COLORS[ORIGINAL_MOSS],
        linestyle=(0, (3, 3)),
        linewidth=0.9,
    )
    parameter_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    parameter_ax.set_ylabel("Trainable parameters (thousands)")
    parameter_ax.grid(axis="y", alpha=0.20)
    for index, count in enumerate(counts):
        parameter_ax.text(
            index, count / 1000.0, f"{count:,}", ha="center", va="bottom",
            fontsize=5.6,
        )

    matched = [
        summaries[arm]["matched_500_last_10_mean_energy_per_site"] for arm in ARMS
    ]
    energy_ax.scatter(
        positions, matched, c=colors, s=32, zorder=3, label="All models at step 500"
    )
    original_extended = summaries[ORIGINAL_MOSS][
        "endpoint_last_10_mean_energy_per_site"
    ]
    energy_ax.scatter(
        [positions[0] + 0.16],
        [original_extended],
        marker="*",
        s=70,
        c=[COLORS[ORIGINAL_MOSS]],
        edgecolors="white",
        linewidths=0.5,
        zorder=4,
        label="Original Moss at step 2000",
    )
    add_reference(energy_ax)
    energy_ax.set_xlim(-0.30, len(ARMS) - 0.70)
    energy_ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    energy_ax.set_ylabel(r"Last-10 mean $E/N$")
    energy_ax.grid(axis="y", alpha=0.20)
    energy_ax.legend(loc="best", fontsize=5.6)
    panel_label(parameter_ax, "a")
    panel_label(energy_ax, "b")
    fig.suptitle(f"Seed {seed}: parameter budget and outcome", fontsize=7)
    save_figure(fig, figures / "figure-05-parameter-budget-and-outcome")


def seed_report(seed, summaries, contrasts):
    text = f"""# Seed {seed} result

Original Moss was trained for 2,000 updates. Each shared-WavKAN arm retained
the prior 500-update budget. All models use the same seed-{seed} original-Moss
snapshot for every retained tensor; candidate and update WavKAN amplitudes are
also paired exactly. Lower energy is better.

## Outcomes

| Arm | Steps | Params | Last-10 at step 500 | Endpoint last-10 | Best E/N (step) | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for arm in ARMS:
        row = summaries[arm]
        text += (
            f"| {LABELS[arm]} | {row['steps']} | {row['parameter_count']:,} | "
            f"{row['matched_500_last_10_mean_energy_per_site']:.8f} | "
            f"{row['endpoint_last_10_mean_energy_per_site']:.8f} | "
            f"{row['best_energy_per_site']:.8f} ({row['best_energy_step']}) | "
            f"{row['recorded_training_seconds']:.2f} s |\n"
        )
    text += """

## Contrasts

| Replacement | Delta at matched step 500 | Delta at requested endpoints |
| --- | ---: | ---: |
"""
    for row in contrasts:
        text += (
            f"| {LABELS[row['variant_arm']]} | "
            f"{row['matched_500_last_10_difference']:.8f} | "
            f"{row['requested_endpoint_last_10_difference']:.8f} |\n"
        )
    text += """

The first delta compares both models at step 500. The requested-endpoint delta
compares WavKAN at step 500 with original Moss at step 2,000. They answer
different questions and must not be treated as the same estimator. This is a
training-trajectory comparison without an independent post-checkpoint
evaluation.
"""
    return text


def plot_per_seed(seed_output, seed, records, summaries):
    figures = seed_output / "figures"
    figures.mkdir()
    plot_seed_energy_step(figures, seed, records)
    plot_seed_energy_time(figures, seed, records)
    plot_seed_matched_and_tail(figures, seed, records)
    plot_seed_timing(figures, seed, records, summaries)
    plot_seed_budget_outcome(figures, seed, summaries)


def aggregate_by_arm(summary_rows):
    aggregate = []
    numeric_fields = (
        "matched_500_last_10_mean_energy_per_site",
        "matched_500_last_50_mean_energy_per_site",
        "endpoint_last_10_mean_energy_per_site",
        "endpoint_last_50_mean_energy_per_site",
        "best_energy_per_site",
        "recorded_training_seconds",
        "post_trace_median_step_seconds",
    )
    for arm in ARMS:
        selected = [row for row in summary_rows if row["arm"] == arm]
        row = {
            "arm": arm,
            "label": LABELS[arm],
            "seeds": len(selected),
            "steps": selected[0]["steps"],
            "parameter_count": selected[0]["parameter_count"],
        }
        for field in numeric_fields:
            values = np.asarray([item[field] for item in selected], dtype=np.float64)
            row[f"{field}_mean"] = float(np.mean(values))
            row[f"{field}_seed_sd"] = float(np.std(values, ddof=1))
        aggregate.append(row)
    return aggregate


def aggregate_contrasts(contrast_rows):
    aggregate = []
    fields = (
        "matched_500_last_10_difference",
        "matched_500_last_50_difference",
        "requested_endpoint_last_10_difference",
        "recorded_training_time_ratio",
        "post_trace_step_time_ratio",
    )
    for arm in ARMS[1:]:
        selected = [row for row in contrast_rows if row["variant_arm"] == arm]
        row = {"variant_arm": arm, "seeds": len(selected)}
        for field in fields:
            values = np.asarray([item[field] for item in selected], dtype=np.float64)
            row[f"{field}_mean"] = float(np.mean(values))
            row[f"{field}_seed_sd"] = float(np.std(values, ddof=1))
        aggregate.append(row)
    return aggregate


def seed_matrix(records_by_seed, arm, limit):
    values = []
    for seed in SEEDS:
        energy = np.asarray(
            [row["energy_per_site"] for row in records_by_seed[seed][arm]["rows"]]
        )[:limit]
        values.append(rolling(energy))
    return np.asarray(values)


def plot_aggregate_trajectories(figures, records_by_seed):
    fig, (matched_ax, extended_ax) = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH_INCHES, 3.7), constrained_layout=True
    )
    matched_steps = np.arange(ROLLING_WINDOW, MATCHED_STEP + 1)
    for arm in ARMS:
        matrix = seed_matrix(records_by_seed, arm, MATCHED_STEP)
        mean = np.mean(matrix, axis=0)
        sd = np.std(matrix, axis=0, ddof=1)
        matched_ax.fill_between(
            matched_steps, mean - sd, mean + sd, color=COLORS[arm], alpha=0.12,
            linewidth=0,
        )
        matched_ax.plot(
            matched_steps, mean, color=COLORS[arm], linewidth=1.5,
            label=LABELS[arm],
        )
    original = seed_matrix(records_by_seed, ORIGINAL_MOSS, ORIGINAL_STEPS)
    original_steps = np.arange(ROLLING_WINDOW, ORIGINAL_STEPS + 1)
    mean = np.mean(original, axis=0)
    sd = np.std(original, axis=0, ddof=1)
    extended_ax.fill_between(
        original_steps, mean - sd, mean + sd, color=COLORS[ORIGINAL_MOSS],
        alpha=0.14, linewidth=0,
    )
    extended_ax.plot(
        original_steps, mean, color=COLORS[ORIGINAL_MOSS], linewidth=1.5,
        label="Original Moss mean ± seed SD",
    )
    for ax in (matched_ax, extended_ax):
        add_reference(ax)
        ax.grid(True, alpha=0.20)
        ax.set_xlabel("Training step")
    matched_ax.set_xlim(ROLLING_WINDOW, MATCHED_STEP)
    matched_ax.set_ylabel(r"Trailing-10 mean $E/N$")
    matched_ax.set_title("Matched 500-step prefix")
    matched_ax.legend(loc="best", fontsize=5.6)
    extended_ax.set_xlim(ROLLING_WINDOW, ORIGINAL_STEPS)
    extended_ax.set_ylabel(r"Trailing-10 mean $E/N$")
    extended_ax.set_title("Original Moss extension to 2,000 steps")
    extended_ax.legend(loc="best", fontsize=5.6)
    panel_label(matched_ax, "a")
    panel_label(extended_ax, "b")
    save_figure(fig, figures / "aggregate-01-seed-mean-trajectories")


def plot_aggregate_outcomes(figures, aggregate_rows):
    by_arm = {row["arm"]: row for row in aggregate_rows}
    positions = np.arange(len(ARMS))
    fig, (matched_ax, endpoint_ax) = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH_INCHES, 3.5), constrained_layout=True
    )
    for ax, metric, title in (
        (
            matched_ax,
            "matched_500_last_10_mean_energy_per_site",
            "All models at step 500",
        ),
        (
            endpoint_ax,
            "endpoint_last_10_mean_energy_per_site",
            "Requested endpoints: Moss 2000, WavKAN 500",
        ),
    ):
        means = [by_arm[arm][f"{metric}_mean"] for arm in ARMS]
        sds = [by_arm[arm][f"{metric}_seed_sd"] for arm in ARMS]
        ax.errorbar(
            positions,
            means,
            yerr=sds,
            fmt="none",
            ecolor="#374151",
            elinewidth=0.9,
            capsize=3,
            zorder=2,
        )
        ax.scatter(positions, means, c=[COLORS[arm] for arm in ARMS], s=38, zorder=3)
        add_reference(ax)
        ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
        ax.set_ylabel(r"Last-10 mean $E/N$ (mean ± seed SD)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.20)
    panel_label(matched_ax, "a")
    panel_label(endpoint_ax, "b")
    save_figure(fig, figures / "aggregate-02-outcomes")


def plot_aggregate_paired_differences(figures, contrasts):
    fig, (matched_ax, endpoint_ax) = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH_INCHES, 3.5), constrained_layout=True
    )
    positions = np.arange(len(ARMS) - 1)
    jitter = np.linspace(-0.08, 0.08, len(SEEDS))
    for ax, field, title in (
        (
            matched_ax,
            "matched_500_last_10_difference",
            "Paired difference at step 500",
        ),
        (
            endpoint_ax,
            "requested_endpoint_last_10_difference",
            "WavKAN step 500 minus Moss step 2000",
        ),
    ):
        for index, arm in enumerate(ARMS[1:]):
            selected = [row for row in contrasts if row["variant_arm"] == arm]
            values = np.asarray([row[field] for row in selected])
            ax.scatter(
                index + jitter,
                values,
                color=COLORS[arm],
                s=24,
                alpha=0.90,
                zorder=3,
            )
            ax.plot(
                [index - 0.14, index + 0.14],
                [np.mean(values), np.mean(values)],
                color="#111827",
                linewidth=1.2,
                zorder=4,
            )
        ax.axhline(0.0, color="#6B7280", linestyle=(0, (3, 3)), linewidth=0.9)
        ax.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS[1:]])
        ax.set_ylabel(r"Paired difference in last-10 $E/N$")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.20)
        ax.text(
            0.02,
            0.97,
            "Negative favors WavKAN",
            transform=ax.transAxes,
            fontsize=5.6,
            color="#4B5563",
            va="top",
        )
    panel_label(matched_ax, "a")
    panel_label(endpoint_ax, "b")
    save_figure(fig, figures / "aggregate-03-paired-differences")


def aggregate_report(aggregate_rows, aggregate_differences):
    by_arm = {row["arm"]: row for row in aggregate_rows}
    text = """# Three-seed J1-J2 original-Moss extension

The same randomly selected seeds (1584, 3353, and 5808) were used for original
Moss and all three shared-WavKAN replacements. Original Moss was trained for
2,000 updates; WavKAN arms retained the preceding 500-update budget. Therefore
the matched-step and requested-endpoint comparisons are reported separately.

## Aggregate outcomes

| Arm | Steps | Last-10 at step 500, mean ± seed SD | Endpoint last-10, mean ± seed SD |
| --- | ---: | ---: | ---: |
"""
    for arm in ARMS:
        row = by_arm[arm]
        text += (
            f"| {LABELS[arm]} | {row['steps']} | "
            f"{row['matched_500_last_10_mean_energy_per_site_mean']:.8f} ± "
            f"{row['matched_500_last_10_mean_energy_per_site_seed_sd']:.8f} | "
            f"{row['endpoint_last_10_mean_energy_per_site_mean']:.8f} ± "
            f"{row['endpoint_last_10_mean_energy_per_site_seed_sd']:.8f} |\n"
        )
    text += """

## Paired differences to original Moss

| Replacement | At step 500, mean ± seed SD | Requested endpoints, mean ± seed SD |
| --- | ---: | ---: |
"""
    for row in aggregate_differences:
        text += (
            f"| {LABELS[row['variant_arm']]} | "
            f"{row['matched_500_last_10_difference_mean']:.8f} ± "
            f"{row['matched_500_last_10_difference_seed_sd']:.8f} | "
            f"{row['requested_endpoint_last_10_difference_mean']:.8f} ± "
            f"{row['requested_endpoint_last_10_difference_seed_sd']:.8f} |\n"
        )
    text += """

Negative differences favor WavKAN. The matched-step column compares all models
at update 500. The requested-endpoint column compares each WavKAN arm at update
500 with original Moss at update 2,000; it is not a matched-step causal
contrast. Seed SD uses the three independent run seeds. With n=3, no p-values
or confidence intervals are reported. Training rows within a run are correlated
optimizer states, and no independent post-checkpoint evaluation was added.
"""
    return text


def main():
    args = parse_args()
    run_root = args.run_root.resolve()
    output = run_root / "analysis"
    output.mkdir(parents=True, exist_ok=False)
    per_seed_root = output / "seeds"
    per_seed_root.mkdir()
    aggregate_figures = output / "figures"
    aggregate_figures.mkdir()

    records_by_seed = {}
    summary_rows = []
    contrast_rows = []
    combined_rows = []
    source_hashes = {}
    snapshot_hashes = set()
    wavelet_hashes_by_seed = {}

    for seed in SEEDS:
        records = {arm: load_run(run_root, seed, arm) for arm in ARMS}
        verify_seed_pairing(seed, records)
        records_by_seed[seed] = records
        snapshot_hashes.add(records[ORIGINAL_MOSS]["initialization"]["snapshot_sha256"])
        wavelet_hashes_by_seed[seed] = records["wavkan_candidate_W"][
            "initialization"
        ]["wavkan_tensor_sha256"]["wavelet_weights"]
        summaries = {
            arm: summarize(seed, arm, records[arm]) for arm in ARMS
        }
        contrasts = build_contrasts(seed, summaries)
        summary_rows.extend(summaries[arm] for arm in ARMS)
        contrast_rows.extend(contrasts)
        for arm in ARMS:
            for row in records[arm]["rows"]:
                combined_rows.append({"seed": seed, "arm": arm, **row})
        seed_output = per_seed_root / f"seed_{seed}"
        seed_output.mkdir()
        write_csv(seed_output / "numeric-summary.csv", list(summaries.values()))
        write_json(seed_output / "numeric-summary.json", summaries)
        write_csv(seed_output / "direct-to-original-contrasts.csv", contrasts)
        write_json(seed_output / "direct-to-original-contrasts.json", contrasts)
        (seed_output / "analysis-report.md").write_text(
            seed_report(seed, summaries, contrasts)
        )
        plot_per_seed(seed_output, seed, records, summaries)
        source_hashes[str(seed)] = {
            arm: records[arm]["hashes"] for arm in ARMS
        }

    if len(snapshot_hashes) != len(SEEDS):
        raise RuntimeError("seed-specific original-Moss snapshots are not distinct")
    if len(set(wavelet_hashes_by_seed.values())) != len(SEEDS):
        raise RuntimeError("seed-specific WavKAN amplitude initializations are not distinct")

    aggregate_rows = aggregate_by_arm(summary_rows)
    aggregate_differences = aggregate_contrasts(contrast_rows)
    write_csv(output / "combined-training.csv", combined_rows)
    write_csv(output / "per-run-summary.csv", summary_rows)
    write_json(output / "per-run-summary.json", summary_rows)
    write_csv(output / "per-seed-paired-contrasts.csv", contrast_rows)
    write_json(output / "per-seed-paired-contrasts.json", contrast_rows)
    write_csv(output / "aggregate-by-arm.csv", aggregate_rows)
    write_json(output / "aggregate-by-arm.json", aggregate_rows)
    write_csv(output / "aggregate-paired-contrasts.csv", aggregate_differences)
    write_json(output / "aggregate-paired-contrasts.json", aggregate_differences)
    write_json(output / "source-hashes.json", source_hashes)
    write_json(
        output / "protocol-audit.json",
        {
            "run_root": str(run_root),
            "seeds": list(SEEDS),
            "arms": list(ARMS),
            "run_count": len(SEEDS) * len(ARMS),
            "original_steps": ORIGINAL_STEPS,
            "wavkan_steps": WAVKAN_STEPS,
            "matched_step": MATCHED_STEP,
            "total_training_rows": len(combined_rows),
            "expected_total_training_rows": len(SEEDS)
            * (ORIGINAL_STEPS + 3 * WAVKAN_STEPS),
            "source_hashes_verified": True,
            "retained_initialization_pairing_verified": True,
            "candidate_update_wavelet_pairing_verified": True,
            "seed_specific_snapshots_verified": True,
            "seed_specific_wavelet_initializations_verified": True,
            "chunking_active": False,
            "independent_post_checkpoint_evaluation": False,
            "inferential_statistics_performed": False,
            "analyzer_sha256": sha256(Path(__file__)),
        },
    )

    plot_aggregate_trajectories(aggregate_figures, records_by_seed)
    plot_aggregate_outcomes(aggregate_figures, aggregate_rows)
    plot_aggregate_paired_differences(aggregate_figures, contrast_rows)
    (output / "analysis-report.md").write_text(
        aggregate_report(aggregate_rows, aggregate_differences)
    )
    (output / "figure-catalog.md").write_text(
        """# Figure catalog

Each `seeds/seed_<seed>/figures/` directory contains five seed-specific figures:
energy versus step, energy versus time, matched prefix plus endpoint tail,
runtime, and parameter budget plus outcome. Each is exported as SVG, PDF,
600-dpi PNG, and 600-dpi TIFF.

The root `figures/` directory contains three aggregate figures: seed-mean
trajectories, mean outcomes with seed SD, and paired per-seed differences.
No training row is filtered. Endpoint-relative tail curves preserve each arm's
actual endpoint and are labeled with the unequal step budgets.
"""
    )
    (output / "stats-appendix.md").write_text(
        """# Statistics appendix

- Independent seeds per arm: 3 (1584, 3353, 5808).
- Training rows: 2,000 per original-Moss run and 500 per WavKAN run.
- Total rows: 10,500, retained without filtering.
- Trajectory smoothing: trailing-10 arithmetic mean.
- Per-step bands: within-step Monte Carlo SEM from 100 samples.
- Aggregate bands/error bars: sample SD across the three run seeds.
- No p-values or confidence intervals are reported for n=3.
- Matched contrasts use the last 10 rows through step 500 for every model.
- Requested-endpoint contrasts use WavKAN step 500 minus Moss step 2,000.
- No independent post-checkpoint evaluation was performed.
"""
    )
    print(
        "ANALYSIS_DONE "
        f"runs={len(summary_rows)} rows={len(combined_rows)} seeds={list(SEEDS)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
