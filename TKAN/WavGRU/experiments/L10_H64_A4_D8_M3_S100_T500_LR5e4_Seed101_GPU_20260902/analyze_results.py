"""Validate WavGRU artifacts and compare with the matched parent SineGRU."""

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
WAVGRU = PROJECT.parents[1]
SINEGRU = WAVGRU.parent / "SineGRU"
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
COLORS = {"parent": "#6B7280", "wav": "#D55E00"}
LABELS = {"parent": "Parent SineGRU", "wav": "Morlet WavGRU"}
NEEL_ENERGY_PER_SITE = -0.5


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
            "axes.linewidth": 0.8,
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
        [row["cumulative_training_seconds"] for row in rows], np.float64
    )
    if not np.all(np.diff(cumulative) > 0.0):
        raise RuntimeError(f"non-increasing cumulative time in {run_dir}")
    recorded_seconds = sum(row["step_seconds"] for row in rows)
    if not math.isclose(recorded_seconds, result["training_seconds"], abs_tol=1e-6):
        raise RuntimeError(f"timing mismatch in {run_dir}")
    if not math.isclose(cumulative[-1], result["training_wall_seconds"], abs_tol=1e-3):
        raise RuntimeError(f"cumulative timing mismatch in {run_dir}")
    checkpoint = Path(result["checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = run_dir.parent.parent / checkpoint
    if not checkpoint.with_suffix(".index").exists():
        raise RuntimeError(f"missing checkpoint index for {run_dir}")
    return protocol, result, rows


def rolling(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def summarize(name, result, rows):
    energies = np.asarray([row["energy_per_site"] for row in rows])
    seconds = np.asarray([row["step_seconds"] for row in rows])
    moving = rolling(energies)
    best = int(np.argmin(energies))
    return {
        "model": name,
        "parameter_count": int(result["parameter_count"]),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_single_row_energy_per_site": float(energies[best]),
        "best_single_row_step": best + 1,
        "best_single_row_energy_std_per_site": float(
            rows[best]["energy_std_per_site"]
        ),
        "best_10_step_mean_energy_per_site": float(np.min(moving)),
        "best_10_step_mean_end_step": int(np.argmin(moving) + 10),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "last_50_sd_across_correlated_steps": float(np.std(energies[-50:])),
        "training_seconds": float(result["training_seconds"]),
        "training_wall_seconds": float(result["training_wall_seconds"]),
        "wall_seconds": float(result["wall_seconds"]),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "post_trace_steps_per_second": float(1.0 / np.mean(seconds[1:])),
    }


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_single(figures, protocol, rows):
    steps = np.asarray([row["step"] for row in rows])
    times = np.asarray([row["cumulative_training_seconds"] for row in rows])
    energies = np.asarray([row["energy_per_site"] for row in rows])
    std = np.asarray([row["energy_std_per_site"] for row in rows])
    sem = std / math.sqrt(int(protocol["samples_per_step"]))
    moving = rolling(energies)
    for axis_values, xlabel, filename in (
        (
            steps,
            "Training step (energy sampled before update)",
            "figure-01-wavgru-energy-vs-step",
        ),
        (
            times,
            "Cumulative recorded training time (s, includes tracing)",
            "figure-02-wavgru-energy-vs-time",
        ),
    ):
        fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
        if filename.endswith("step"):
            ax.fill_between(
                axis_values,
                energies - sem,
                energies + sem,
                color=COLORS["wav"],
                alpha=0.16,
                linewidth=0,
                label="Within-step Monte Carlo SEM",
            )
        ax.plot(
            axis_values,
            energies,
            color=COLORS["wav"],
            alpha=0.40,
            linewidth=0.8,
            label="Per-step energy",
        )
        ax.plot(
            axis_values[9:],
            moving,
            color=COLORS["wav"],
            linewidth=2.0,
            label="Trailing 10-step mean",
        )
        ax.axhline(
            NEEL_ENERGY_PER_SITE,
            color="#4B5563",
            linestyle="--",
            linewidth=1.0,
            label="Classical Néel E/N = -0.5",
        )
        ax.scatter([axis_values[-1]], [energies[-1]], color="black", s=20, zorder=5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Energy per site, E/N")
        ax.set_xlim(axis_values[0], axis_values[-1])
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        save_figure(fig, figures / filename)


def plot_comparison(figures, runs):
    fig, (step_ax, time_ax) = plt.subplots(
        1, 2, figsize=(7.4, 3.5), constrained_layout=True
    )
    for name in ("parent", "wav"):
        rows = runs[name]
        steps = np.asarray([row["step"] for row in rows])
        times = np.asarray([row["cumulative_training_seconds"] for row in rows])
        energies = np.asarray([row["energy_per_site"] for row in rows])
        moving = rolling(energies)
        step_ax.plot(steps, energies, color=COLORS[name], alpha=0.10, linewidth=0.5)
        step_ax.plot(
            steps[9:], moving, color=COLORS[name], linewidth=1.8, label=LABELS[name]
        )
        time_ax.plot(times, energies, color=COLORS[name], alpha=0.10, linewidth=0.5)
        time_ax.plot(
            times[9:], moving, color=COLORS[name], linewidth=1.8, label=LABELS[name]
        )
    for label, ax in zip(("a", "b"), (step_ax, time_ax)):
        ax.axhline(
            NEEL_ENERGY_PER_SITE,
            color="#4B5563",
            linestyle="--",
            linewidth=0.9,
        )
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        ax.text(0.02, 0.97, label, transform=ax.transAxes, va="top", fontweight="bold")
    step_ax.set_xlabel("Training step")
    step_ax.set_ylabel("Energy per site, E/N")
    step_ax.set_xlim(1, 500)
    time_ax.set_xlabel("Cumulative training time (s)")
    save_figure(fig, figures / "figure-03-parent-vs-wavgru-energy")


def plot_timing(figures, runs, summaries):
    fig, (curve_ax, total_ax) = plt.subplots(
        1, 2, figsize=(7.4, 3.5), constrained_layout=True
    )
    for name in ("parent", "wav"):
        steps = np.asarray([row["step"] for row in runs[name]])
        seconds = np.asarray([row["step_seconds"] for row in runs[name]])
        curve_ax.plot(steps, seconds, color=COLORS[name], linewidth=1.0, label=LABELS[name])
    curve_ax.set_yscale("log")
    curve_ax.set_xlabel("Training step")
    curve_ax.set_ylabel("Step time (s, log scale)")
    curve_ax.grid(True, which="both", alpha=0.25)
    curve_ax.legend(loc="best")
    totals = [summaries[name]["training_seconds"] for name in ("parent", "wav")]
    bars = total_ax.bar(
        np.arange(2), totals, color=[COLORS["parent"], COLORS["wav"]], width=0.62
    )
    total_ax.set_xticks(np.arange(2), ["SineGRU", "WavGRU"])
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


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    configure_matplotlib()
    wav_protocol, wav_result, wav_rows = read_run(args.run_dir)
    parent_protocol, parent_result, parent_rows = read_run(PARENT_RUN)
    for field in MATCHED_PROTOCOL_FIELDS:
        if wav_protocol[field] != parent_protocol[field]:
            raise RuntimeError(f"matched protocol field differs: {field}")
    if wav_protocol["isolated_change"] != (
        "five_SineKAN_transforms_to_parameter_matched_Morlet_WavKAN"
    ):
        raise RuntimeError("unexpected WavGRU intervention")
    if wav_protocol["wavelet_family"] != "real_morlet":
        raise RuntimeError("unexpected wavelet family")
    if wav_protocol["wavelets_per_edge"] != 3:
        raise RuntimeError("unexpected wavelet count")
    if wav_result["parameter_count"] != 56_540:
        raise RuntimeError("unexpected WavGRU parameter count")
    if parent_result["parameter_count"] != 56_540:
        raise RuntimeError("unexpected parent parameter count")
    verify_source_hashes(
        wav_protocol,
        {
            "WavGRU/model.py": WAVGRU / "model.py",
            "WavGRU/nqs.py": WAVGRU / "nqs.py",
            "parent/SineGRU/model.py": SINEGRU / "model.py",
            "parent/SineGRU/nqs.py": SINEGRU / "nqs.py",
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
    runs = {"parent": parent_rows, "wav": wav_rows}
    summaries = {
        "parent": summarize("parent_sinegru", parent_result, parent_rows),
        "wav": summarize("parameter_matched_morlet_wavgru", wav_result, wav_rows),
    }
    comparison = {
        "primary_metric": "last_10_mean_energy_per_site",
        "lower_is_better": True,
        "independent_seed_count_per_model": 1,
        "wav_minus_parent_last_10": summaries["wav"]["last_10_mean_energy_per_site"]
        - summaries["parent"]["last_10_mean_energy_per_site"],
        "wav_minus_parent_last_50": summaries["wav"]["last_50_mean_energy_per_site"]
        - summaries["parent"]["last_50_mean_energy_per_site"],
        "wav_minus_parent_final": summaries["wav"]["final_energy_per_site"]
        - summaries["parent"]["final_energy_per_site"],
        "training_time_ratio_wav_over_parent": summaries["wav"]["training_seconds"]
        / summaries["parent"]["training_seconds"],
        "post_trace_mean_step_time_ratio_wav_over_parent": summaries["wav"][
            "post_trace_mean_step_seconds"
        ]
        / summaries["parent"]["post_trace_mean_step_seconds"],
        "parameter_difference": summaries["wav"]["parameter_count"]
        - summaries["parent"]["parameter_count"],
        "inferential_statistics_performed": False,
        "source_hashes_verified": True,
    }
    output = args.run_dir / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_single(figures, wav_protocol, wav_rows)
    plot_comparison(figures, runs)
    plot_timing(figures, runs, summaries)
    write_csv(output / "numeric-summary.csv", [summaries[name] for name in ("parent", "wav")])
    combined = []
    for name in ("parent", "wav"):
        combined.extend({"model": name, **row} for row in runs[name])
    write_csv(output / "combined-training.csv", combined)
    payload = {"summaries": summaries, "comparison": comparison}
    (output / "numeric-summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    delta = comparison["wav_minus_parent_last_10"]
    direction = "lower" if delta < 0.0 else "higher"
    (output / "analysis-report.md").write_text(
        f"""# Parameter-matched Morlet WavGRU one-seed comparison

Both runs use periodic L=10, H=64, A=4, D=8, five branches, 56,540
trainables, 100 samples/update, 500 Adam updates, learning rate 5e-4, a complex
phase head, and no Marshall/U(1)/C4v/parity/clipping. Protocol fields, source
hashes, complete rows, finite values, monotonic clocks, and checkpoints passed.

| Model | Final E/N | Best row E/N | Last-10 E/N | Last-50 E/N | Training s | Later median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SineGRU | {summaries['parent']['final_energy_per_site']:.10f} | {summaries['parent']['best_single_row_energy_per_site']:.10f} | {summaries['parent']['last_10_mean_energy_per_site']:.10f} | {summaries['parent']['last_50_mean_energy_per_site']:.10f} | {summaries['parent']['training_seconds']:.3f} | {summaries['parent']['post_trace_median_step_seconds']:.4f} |
| WavGRU | {summaries['wav']['final_energy_per_site']:.10f} | {summaries['wav']['best_single_row_energy_per_site']:.10f} | {summaries['wav']['last_10_mean_energy_per_site']:.10f} | {summaries['wav']['last_50_mean_energy_per_site']:.10f} | {summaries['wav']['training_seconds']:.3f} | {summaries['wav']['post_trace_median_step_seconds']:.4f} |

WavGRU is {abs(delta):.10f}/site {direction} on the predeclared last-10
training metric (`wav - parent = {delta:+.10f}`). This is a descriptive
one-seed finite-budget result, not an independent checkpoint evaluation or an
inferential architecture ranking. Every energy row was retained.
"""
    )
    (output / "stats-appendix.md").write_text(
        f"""# Statistical appendix

- Independent seeds per model: 1.
- Sequential rows per model: {wav_protocol['steps']} correlated optimizer states.
- Monte Carlo samples per update: {wav_protocol['samples_per_step']}.
- Primary metric: last-10 mean training E/N; WavGRU-parent={delta:+.10f}.
- Figure ribbon: within-step local-energy SEM, not seed uncertainty.
- Rows filtered or downsampled: none.
- Protocol, source-hash, finite-value, timing, and checkpoint validation: passed.
- Inferential tests: not performed.
- First step includes TensorFlow graph tracing.
- Independent post-checkpoint evaluation: not performed.
"""
    )
    (output / "figure-catalog.md").write_text(
        f"""# Figure catalog

All figures are exported as editable SVG, PDF, 600-DPI PNG, and 600-DPI TIFF.

1. `figure-01-wavgru-energy-vs-step`: all WavGRU rows, trailing-10 mean,
   within-step SEM, and the classical Neel E/N=-0.5 reference.
2. `figure-02-wavgru-energy-vs-time`: the same trajectory against cumulative
   recorded training time including the first traced step.
3. `figure-03-parent-vs-wavgru-energy`: matched SineGRU/WavGRU trailing means by
   optimizer step and cumulative time; last-10 delta={delta:+.10f}/site.
4. `figure-04-training-time-comparison`: per-step time on a log scale and total
   recorded training time for both runs.

The curves are one-seed correlated training diagnostics. The final checkpoint
is one update newer than the final energy row and was not independently
evaluated.
"""
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
