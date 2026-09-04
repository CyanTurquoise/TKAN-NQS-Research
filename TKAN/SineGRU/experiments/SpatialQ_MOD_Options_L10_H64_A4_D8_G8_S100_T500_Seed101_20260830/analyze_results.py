"""Compare global-q MOD control with three spatial-q routing options."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parent
SINEGRU = PROJECT.parents[1]
CONTROL_RUN = (
    SINEGRU
    / "experiments/PaperRemedies_AGD_MOD_L10_H64_A4_D8_G8_S100_T500_Seed101_20260829"
    / "results/paper_remedies_l10_seed101/modulus"
)
MODELS = ("control", "avg4", "two_dir", "four_dir")
LABELS = {
    "control": "Global snake q (prior GPU reference)",
    "avg4": "Spatial q: four-slot average",
    "two_dir": "Spatial q: horizontal + upper",
    "four_dir": "Spatial q: four separate directions",
}
COLORS = {
    "control": "#666666",
    "avg4": "#0072B2",
    "two_dir": "#E69F00",
    "four_dir": "#009E73",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def read_rows(path):
    with path.open(newline="") as handle:
        rows = []
        for raw in csv.DictReader(handle):
            row = {key: float(value) for key, value in raw.items()}
            row["step"] = int(row["step"])
            rows.append(row)
    return rows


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


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def rolling(values):
    return np.convolve(values, np.ones(10) / 10.0, mode="valid")


def summarize(name, rows, result, diagnostic):
    energies = np.asarray([row["energy_per_site"] for row in rows])
    entropy = np.asarray([-row["mean_log_probability"] for row in rows])
    gradients = np.asarray([row["gradient_global_norm"] for row in rows])
    seconds = np.asarray([row["step_seconds"] for row in rows])
    unique = np.asarray([row["unique_configuration_count"] for row in rows])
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
        "last_50_sd_across_steps": float(np.std(energies[-50:])),
        "final_entropy_proxy_nats": float(entropy[-1]),
        "last_50_median_entropy_proxy_nats": float(np.median(entropy[-50:])),
        "maximum_gradient_norm": float(np.max(gradients)),
        "maximum_gradient_step": int(np.argmax(gradients) + 1),
        "last_50_mean_unique_configurations": float(np.mean(unique[-50:])),
        "training_seconds": float(result["training_seconds"]),
        "first_step_seconds": float(seconds[0]),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "diagnostic_energy_per_site": diagnostic["energy_per_site"],
        "diagnostic_offdiagonal_real_per_site": diagnostic[
            "offdiagonal_real_per_site"
        ],
        "diagnostic_mean_ratio_magnitude": diagnostic[
            "mean_ratio_magnitude_opposite"
        ],
        "diagnostic_rms_phase_error": diagnostic[
            "rms_circular_error_to_pi_radians"
        ],
        "diagnostic_unique_configurations": diagnostic[
            "unique_configurations"
        ],
        "diagnostic_exact_neel_fraction": diagnostic["exact_neel_fraction"],
    }


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    run_paths = {
        "control": CONTROL_RUN,
        "avg4": args.run_root / "avg4",
        "two_dir": args.run_root / "two_dir",
        "four_dir": args.run_root / "four_dir",
    }
    rows = {name: read_rows(path / "training.csv") for name, path in run_paths.items()}
    results = {
        name: json.loads((path / "result.json").read_text())
        for name, path in run_paths.items()
    }
    diagnostics = {
        name: json.loads((path / "checkpoint_diagnostics.json").read_text())
        for name, path in run_paths.items()
    }
    for name in MODELS:
        if len(rows[name]) != 500:
            raise RuntimeError(f"{name} does not contain 500 rows")
        values = np.asarray(
            [
                [
                    row["energy_per_site"],
                    row["energy_std_per_site"],
                    row["mean_log_probability"],
                    row["gradient_global_norm"],
                    row["step_seconds"],
                ]
                for row in rows[name]
            ]
        )
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"{name} contains non-finite training values")
    summaries = {
        name: summarize(name, rows[name], results[name], diagnostics[name])
        for name in MODELS
    }
    comparisons = {
        name: {
            "last_10_delta_vs_control": (
                summaries[name]["last_10_mean_energy_per_site"]
                - summaries["control"]["last_10_mean_energy_per_site"]
            ),
            "last_50_delta_vs_control": (
                summaries[name]["last_50_mean_energy_per_site"]
                - summaries["control"]["last_50_mean_energy_per_site"]
            ),
            "diagnostic_delta_vs_control": (
                summaries[name]["diagnostic_energy_per_site"]
                - summaries["control"]["diagnostic_energy_per_site"]
            ),
            "timing_comparable_to_control": False,
            "descriptive_last_10_improvement": (
                summaries[name]["last_10_mean_energy_per_site"]
                < summaries["control"]["last_10_mean_energy_per_site"]
            ),
        }
        for name in ("avg4", "two_dir", "four_dir")
    }
    output = args.run_root / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True)
    configure_matplotlib()

    fig, ax = plt.subplots(figsize=(7.0, 4.3), constrained_layout=True)
    for name in MODELS:
        steps = np.asarray([row["step"] for row in rows[name]])
        energies = np.asarray([row["energy_per_site"] for row in rows[name]])
        ax.plot(steps, energies, color=COLORS[name], alpha=0.14, linewidth=0.6)
        ax.plot(
            steps[9:],
            rolling(energies),
            color=COLORS[name],
            linewidth=1.8,
            linestyle="--" if name == "control" else "-",
            label=LABELS[name],
        )
    ax.set_xlabel("Training step (ordinary energy sampled before update)")
    ax.set_ylabel("Energy per site, E/N")
    ax.set_xlim(1, 500)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-01-energy-per-site-comparison")

    fig, ax = plt.subplots(figsize=(7.0, 3.8), constrained_layout=True)
    for name in MODELS:
        ax.plot(
            [row["step"] for row in rows[name]],
            [-row["mean_log_probability"] for row in rows[name]],
            color=COLORS[name],
            linewidth=1.05,
            label=LABELS[name],
        )
    ax.set_xlabel("Training step")
    ax.set_ylabel(r"Sampled entropy proxy, $-\langle\log P\rangle$")
    ax.set_yscale("log")
    ax.set_xlim(1, 500)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-02-entropy-proxy-comparison")

    timing_models = ("avg4", "two_dir", "four_dir")
    timing_positions = np.arange(3)
    fig, (total_ax, median_ax) = plt.subplots(
        1,
        2,
        figsize=(7.0, 3.4),
        constrained_layout=True,
    )
    total_ax.bar(
        timing_positions,
        [summaries[name]["training_seconds"] for name in timing_models],
        color=[COLORS[name] for name in timing_models],
    )
    median_ax.bar(
        timing_positions,
        [summaries[name]["post_trace_median_step_seconds"] for name in timing_models],
        color=[COLORS[name] for name in timing_models],
    )
    timing_labels = ["Avg4", "Two", "Four"]
    total_ax.set_xticks(timing_positions, timing_labels)
    median_ax.set_xticks(timing_positions, timing_labels)
    total_ax.set_ylabel("Recorded 500-step time (s)")
    median_ax.set_ylabel("Median post-trace step time (s)")
    total_ax.grid(axis="y", alpha=0.25)
    median_ax.grid(axis="y", alpha=0.25)
    save_figure(fig, figures / "figure-03-training-time-comparison")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), constrained_layout=True)
    diagnostic_positions = np.arange(4)
    diagnostic_labels = ["Control", "Avg4", "Two", "Four"]
    diagnostics_values = (
        [summaries[name]["diagnostic_offdiagonal_real_per_site"] for name in MODELS],
        [summaries[name]["diagnostic_mean_ratio_magnitude"] for name in MODELS],
        [summaries[name]["diagnostic_exact_neel_fraction"] for name in MODELS],
    )
    for ax, values, ylabel in zip(
        axes,
        diagnostics_values,
        ("Off-diagonal E/N", "Mean connected ratio", "Exact Néel fraction"),
    ):
        ax.bar(
            diagnostic_positions,
            values,
            color=[COLORS[name] for name in MODELS],
        )
        ax.set_xticks(diagnostic_positions, diagnostic_labels)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    axes[1].set_yscale("log")
    save_figure(fig, figures / "figure-04-checkpoint-mechanism-comparison")

    summary_rows = [summaries[name] for name in MODELS]
    write_csv(output / "numeric-summary.csv", summary_rows)
    (output / "numeric-summary.json").write_text(
        json.dumps({"summaries": summaries, "comparisons": comparisons}, indent=2)
        + "\n"
    )
    (output / "comparison.json").write_text(
        json.dumps(comparisons, indent=2) + "\n"
    )
    combined = []
    for name in MODELS:
        combined.extend(
            {
                "model": name,
                "step": row["step"],
                "energy_per_site": row["energy_per_site"],
                "energy_std_per_site": row["energy_std_per_site"],
                "entropy_proxy_nats": -row["mean_log_probability"],
                "gradient_global_norm": row["gradient_global_norm"],
                "unique_configuration_count": row["unique_configuration_count"],
                "step_seconds": row["step_seconds"],
            }
            for row in rows[name]
        )
    write_csv(output / "combined-training.csv", combined)
    table = "\n".join(
        f"| {LABELS[name]} | {summaries[name]['parameter_count']:,} | "
        f"{summaries[name]['final_energy_per_site']:.9f} | "
        f"{summaries[name]['best_energy_per_site']:.9f} | "
        f"{summaries[name]['last_10_mean_energy_per_site']:.9f} | "
        f"{summaries[name]['last_50_mean_energy_per_site']:.9f} | "
        f"{summaries[name]['diagnostic_energy_per_site']:.9f} | "
        f"{summaries[name]['diagnostic_mean_ratio_magnitude']:.4f} | "
        f"{summaries[name]['training_seconds']:.3f} |"
        for name in MODELS
    )
    (output / "analysis-report.md").write_text(
        f"""# Spatial-q square-modulus comparison

## Analysis question

Under the same one-seed L10/H64/K5/A4/D8/G8, 100-sample, 500-step,
Adam 5e-4, complex/no-symmetry protocol, does replacing the global snake q path
with spatial q routing improve the square-modulus control? The three spatial-q
arms use the same CPU execution. The unchanged control is a prior GPU run and is
an energy reference only; its runtime is not compared with the CPU arms.

| Model | Params | Final E/N | Best E/N | Last-10 E/N | Last-50 E/N | Diagnostic E/N | Ratio | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

## Descriptive decisions

The primary decision metric is the sustained last-10 ordinary sampled energy,
supported by last-50 and matched checkpoint diagnostics. Isolated minima are not
treated as wins. Exact deltas versus the unchanged global-q control are recorded
in `comparison.json`.

## Claim boundary

- Allowed: describe which spatial-q arm had a lower one-seed finite-budget tail
  energy and how its connected-state diagnostics changed.
- Forbidden: statistical superiority or a general claim that 2D q routing is
  better, because there is one seed per arm and exploratory variant selection.
"""
    )
    (output / "stats-appendix.md").write_text(
        """# Statistical appendix

- Independent seeds per arm: 1.
- Sequential rows per arm: 500 correlated optimizer states.
- Samples per update: 100.
- Inferential tests, confidence intervals, and between-seed effect sizes: not valid.
- Primary descriptive metric: last-10 ordinary sampled energy/site.
- Supporting metrics: last-50 mean/SD, checkpoint energy, off-diagonal energy,
  connected amplitude ratio, exact Néel fraction, entropy proxy, and runtime.
- No clipping, epsilon, NaN repair, fallback, U1, Marshall, C4v, or parity was used.
- The three spatial-q timings are CPU-to-CPU comparable. The prior control timing
  is GPU-derived and excluded from timing conclusions.
"""
    )
    (output / "figure-catalog.md").write_text(
        """# Figure catalog

## Figure 1 — Energy per site
- Purpose: determine whether spatial q routing sustainably improves the control.
- Data: all 500 rows; faint raw curves and 10-step moving means.
- Interpretation: use tail behavior, not single-batch minima.

## Figure 2 — Entropy proxy
- Purpose: show whether each routing collapses or maintains configuration support.
- Caveat: self-sampled entropy proxy, not exact wavefunction entropy.

## Figure 3 — Training time
- Purpose: compare total cost and post-trace steady-state cost for the three CPU arms.
- Caveat: first step includes TensorFlow tracing.

## Figure 4 — Checkpoint mechanism
- Purpose: distinguish connected-amplitude improvement from classical Néel energy.
- Data: matched 100-sample seed-1901 checkpoint diagnostics.
"""
    )
    print(json.dumps({"summaries": summaries, "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
