"""Compare Adam, SR, and MinSR for softmax and square-modulus SineGRU."""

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
SOFTMAX_ADAM = (
    SINEGRU
    / "experiments/L10_H64_A4_D8_G8_S100_T500_LR5e4_Seed101_GPU_20260829"
    / "results/l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260829"
)
PAPER_REMEDIES = (
    SINEGRU
    / "experiments/PaperRemedies_AGD_MOD_L10_H64_A4_D8_G8_S100_T500_Seed101_20260829"
    / "results/paper_remedies_l10_seed101"
)
MODULUS_ADAM = PAPER_REMEDIES / "modulus"
MODELS = (
    "softmax_adam",
    "softmax_sr",
    "softmax_minsr",
    "modulus_adam",
    "modulus_sr",
    "modulus_minsr",
)
LABELS = {
    "softmax_adam": "Softmax + Adam",
    "softmax_sr": "Softmax + SR",
    "softmax_minsr": "Softmax + MinSR",
    "modulus_adam": "Modulus + Adam",
    "modulus_sr": "Modulus + SR",
    "modulus_minsr": "Modulus + MinSR",
}
COLORS = {"adam": "#000000", "sr": "#D55E00", "minsr": "#0072B2"}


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


def rolling(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def summarize(name, rows, result, diagnostics):
    energies = np.asarray([row["energy_per_site"] for row in rows])
    seconds = np.asarray([row["step_seconds"] for row in rows])
    return {
        "model": name,
        "probability_output": name.split("_")[0],
        "optimizer": name.split("_")[1],
        "parameter_count": int(result["parameter_count"]),
        "training_rows": len(rows),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "last_50_sd_across_steps": float(np.std(energies[-50:], ddof=0)),
        "training_seconds": float(result["training_seconds"]),
        "first_step_seconds": float(seconds[0]),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "diagnostic_energy_per_site": diagnostics["energy_per_site"],
        "diagnostic_offdiagonal_real_per_site": diagnostics[
            "offdiagonal_real_per_site"
        ],
        "diagnostic_mean_ratio_magnitude": diagnostics[
            "mean_ratio_magnitude_opposite"
        ],
        "diagnostic_rms_phase_error": diagnostics[
            "rms_circular_error_to_pi_radians"
        ],
        "diagnostic_mean_cos_flip_phase": diagnostics[
            "mean_cos_flip_phase_opposite"
        ],
        "diagnostic_exact_neel_fraction": diagnostics["exact_neel_fraction"],
        "diagnostic_staggered_magnetization": diagnostics[
            "mean_absolute_staggered_magnetization"
        ],
    }


def write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    run_paths = {
        "softmax_adam": SOFTMAX_ADAM,
        "softmax_sr": args.run_root / "softmax_sr",
        "softmax_minsr": args.run_root / "softmax_minsr",
        "modulus_adam": MODULUS_ADAM,
        "modulus_sr": args.run_root / "modulus_sr",
        "modulus_minsr": args.run_root / "modulus_minsr",
    }
    rows = {name: read_rows(path / "training.csv") for name, path in run_paths.items()}
    results = {
        name: json.loads((path / "result.json").read_text())
        for name, path in run_paths.items()
    }
    baseline_payload = json.loads(
        (PAPER_REMEDIES / "baseline_checkpoint_diagnostics.json").read_text()
    )
    diagnostics = {
        "softmax_adam": baseline_payload["diagnostics"],
        "modulus_adam": json.loads(
            (MODULUS_ADAM / "checkpoint_diagnostics.json").read_text()
        ),
    }
    for name in ("softmax_sr", "softmax_minsr", "modulus_sr", "modulus_minsr"):
        diagnostics[name] = json.loads(
            (run_paths[name] / "checkpoint_diagnostics.json").read_text()
        )
    for name in MODELS:
        if len(rows[name]) != 500:
            raise RuntimeError(f"{name} does not contain 500 rows")
        if [row["step"] for row in rows[name]] != list(range(1, 501)):
            raise RuntimeError(f"{name} step sequence is incomplete")
        required = (
            "energy_per_site",
            "energy_std_per_site",
            "mean_log_probability",
            "step_seconds",
        )
        values = np.asarray([[row[field] for field in required] for row in rows[name]])
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"{name} contains non-finite training values")
    summaries = {
        name: summarize(name, rows[name], results[name], diagnostics[name])
        for name in MODELS
    }
    comparisons = {}
    for output in ("softmax", "modulus"):
        adam = summaries[f"{output}_adam"]
        sr = summaries[f"{output}_sr"]
        minsr = summaries[f"{output}_minsr"]
        comparisons[output] = {
            "sr_last10_delta_vs_adam": (
                sr["last_10_mean_energy_per_site"]
                - adam["last_10_mean_energy_per_site"]
            ),
            "minsr_last10_delta_vs_adam": (
                minsr["last_10_mean_energy_per_site"]
                - adam["last_10_mean_energy_per_site"]
            ),
            "sr_minus_minsr_last10": (
                sr["last_10_mean_energy_per_site"]
                - minsr["last_10_mean_energy_per_site"]
            ),
            "sr_time_ratio_vs_adam": (
                sr["training_seconds"] / adam["training_seconds"]
            ),
            "minsr_time_ratio_vs_adam": (
                minsr["training_seconds"] / adam["training_seconds"]
            ),
            "sr_time_ratio_vs_minsr": (
                sr["training_seconds"] / minsr["training_seconds"]
            ),
        }
    output = args.run_root / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), constrained_layout=True)
    for ax, probability_output in zip(axes, ("softmax", "modulus")):
        for optimizer in ("adam", "sr", "minsr"):
            name = f"{probability_output}_{optimizer}"
            energies = np.asarray([row["energy_per_site"] for row in rows[name]])
            steps = np.asarray([row["step"] for row in rows[name]])
            ax.plot(steps, energies, color=COLORS[optimizer], alpha=0.15, linewidth=0.6)
            ax.plot(
                steps[9:],
                rolling(energies),
                color=COLORS[optimizer],
                linewidth=1.8,
                label=optimizer.upper() if optimizer != "minsr" else "MinSR",
            )
        ax.set_title(probability_output.capitalize())
        ax.set_xlabel("Training step")
        ax.set_xlim(1, 500)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
    axes[0].set_ylabel("Energy per site, E/N")
    save_figure(fig, figures / "figure-01-energy-per-step-sr-minsr")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), constrained_layout=True)
    for ax, probability_output in zip(axes, ("softmax", "modulus")):
        for optimizer in ("adam", "sr", "minsr"):
            name = f"{probability_output}_{optimizer}"
            ax.plot(
                [row["step"] for row in rows[name]],
                [row["step_seconds"] for row in rows[name]],
                color=COLORS[optimizer],
                linewidth=1.0,
                label=optimizer.upper() if optimizer != "minsr" else "MinSR",
            )
        ax.set_title(probability_output.capitalize())
        ax.set_xlabel("Training step")
        ax.set_xlim(1, 500)
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="best")
    axes[0].set_ylabel("Step time (s, log scale)")
    save_figure(fig, figures / "figure-02-step-time-sr-minsr")

    fig, (total_ax, median_ax) = plt.subplots(
        1, 2, figsize=(7.2, 3.5), constrained_layout=True
    )
    positions = np.arange(len(MODELS))
    colors = [COLORS[name.split("_")[1]] for name in MODELS]
    total_ax.bar(positions, [summaries[name]["training_seconds"] for name in MODELS], color=colors)
    total_ax.set_xticks(positions, ["S-A", "S-SR", "S-M", "M-A", "M-SR", "M-M"], rotation=30)
    total_ax.set_ylabel("Recorded 500-step time (s)")
    total_ax.grid(axis="y", alpha=0.25)
    median_ax.bar(
        positions,
        [summaries[name]["post_trace_median_step_seconds"] for name in MODELS],
        color=colors,
    )
    median_ax.set_xticks(positions, ["S-A", "S-SR", "S-M", "M-A", "M-SR", "M-M"], rotation=30)
    median_ax.set_ylabel("Median post-trace step time (s)")
    median_ax.grid(axis="y", alpha=0.25)
    save_figure(fig, figures / "figure-03-total-and-steady-time")

    fig, axes = plt.subplots(1, 4, figsize=(8.2, 3.2), constrained_layout=True)
    metrics = (
        ("diagnostic_offdiagonal_real_per_site", "Off-diagonal E/N", False),
        ("diagnostic_mean_ratio_magnitude", "Mean connected ratio", True),
        ("diagnostic_rms_phase_error", "RMS phase error (rad)", False),
        ("diagnostic_exact_neel_fraction", "Exact Néel fraction", False),
    )
    for ax, (field, ylabel, log_scale) in zip(axes, metrics):
        ax.bar(positions, [summaries[name][field] for name in MODELS], color=colors)
        ax.set_xticks(positions, ["S-A", "S-SR", "S-M", "M-A", "M-SR", "M-M"], rotation=35)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        if log_scale:
            ax.set_yscale("log")
    save_figure(fig, figures / "figure-04-checkpoint-mechanisms")

    output.mkdir(exist_ok=True)
    write_csv(output / "numeric-summary.csv", [summaries[name] for name in MODELS])
    (output / "numeric-summary.json").write_text(
        json.dumps({"summaries": summaries, "comparisons": comparisons}, indent=2) + "\n"
    )
    (output / "comparison.json").write_text(json.dumps(comparisons, indent=2) + "\n")
    combined = []
    for name in MODELS:
        combined.extend({"model": name, **row} for row in rows[name])
    write_csv(output / "combined-training.csv", combined)
    table_rows = "\n".join(
        "| {label} | {params:,} | {final:.9f} | {best:.9f} | {last10:.9f} | {diag:.9f} | {offdiag:.9f} | {ratio:.3e} | {phase:.3f} | {neel:.3f} | {time:.3f} |".format(
            label=LABELS[name],
            params=summaries[name]["parameter_count"],
            final=summaries[name]["final_energy_per_site"],
            best=summaries[name]["best_energy_per_site"],
            last10=summaries[name]["last_10_mean_energy_per_site"],
            diag=summaries[name]["diagnostic_energy_per_site"],
            offdiag=summaries[name]["diagnostic_offdiagonal_real_per_site"],
            ratio=summaries[name]["diagnostic_mean_ratio_magnitude"],
            phase=summaries[name]["diagnostic_rms_phase_error"],
            neel=summaries[name]["diagnostic_exact_neel_fraction"],
            time=summaries[name]["training_seconds"],
        )
        for name in MODELS
    )
    (output / "analysis-report.md").write_text(
        f"""# SR and MinSR replacement comparison

## Analysis question

Under the matched L10, H64, A4, D8, G8, 100-sample, 500-step,
learning-rate-5e-4, seed-101, no-Marshall/U1/C4v/parity protocol, how do
matrix-free SR and sample-space MinSR change the softmax and square-modulus
SineGRU energy trajectories and compute cost relative to Adam?

The initial concurrent softmax-SR process received SIGTERM after 40 finite rows
and produced no checkpoint. It is preserved under
`softmax_sr_failed_sigterm_step40/`, excluded here, and replaced by the
completed standalone rerun from the same seed and sources.

| Model | Params | Final E/N | Best E/N | Last-10 E/N | Diagnostic E/N | Offdiag E/N | Ratio | Phase RMS | Néel | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table_rows}

SR and MinSR use the same real-parameter complex-wavefunction metric, learning
rate, and damping. MinSR is the sample-space reformulation of the same damped
normal equation; any trajectory difference is numerical/stochastic, not added
model capacity.

## Claim candidates

- Claim: The natural-gradient replacements changed the one-seed finite-budget
  endpoint and runtime relative to the matched Adam controls.
  - Source evidence: complete 500-row curves, solver diagnostics, timing, and
    post-checkpoint mechanism diagnostics.
  - Allowed wording: descriptive result for this fixed learning-rate/damping
    configuration.
  - Forbidden stronger wording: optimally tuned SR/MinSR performance or
    architecture-level superiority.
  - Uncertainty: one seed; the SR learning rate was deliberately inherited from
    Adam rather than tuned independently.
  - Decision: retain only as a replacement-only diagnostic.
"""
    )
    (output / "stats-appendix.md").write_text(
        """# Statistical appendix

- Independent seeds per arm: 1.
- Sequential rows per arm: 500 correlated optimizer states.
- Samples per update: 100.
- New arms: fixed learning rate 5e-4, damping 0.1, no momentum.
- SR solver: matrix-free CG with 250-iteration cap and float64 solve arithmetic.
- MinSR solver: dense 2Ns sample-space solve in float64.
- Inferential tests and confidence intervals: not valid with one seed.
- Optimizer tuning: intentionally not performed; this is a replacement-only test.
- Excluded run: one concurrent softmax-SR attempt stopped by SIGTERM after 40
  rows with no checkpoint; the completed standalone rerun is analyzed.
"""
    )
    (output / "figure-catalog.md").write_text(
        """# Figure catalog

## Figure 1: Energy per training step
- Purpose: compare Adam, SR, and MinSR within each probability output.
- Data: every training row plus a ten-step moving mean; no filtering.
- Interpretation: use tail means rather than isolated minima.

## Figure 2: Step time
- Purpose: show tracing and recurring optimizer costs.
- Data: synchronized per-step wall times on RTX 4090 D GPUs.
- Caveat: the first step includes TensorFlow graph tracing.

## Figure 3: Total and steady-state time
- Purpose: quantify the compute cost of replacing Adam.
- Data: recorded 500-step sum and post-trace median.

## Figure 4: Checkpoint mechanisms
- Purpose: test whether endpoint differences correspond to connected amplitudes,
  phase relations, off-diagonal energy, or classical Néel concentration.
- Data: matched 100-sample seed-1901 checkpoint diagnostics.
"""
    )
    print(json.dumps({"summaries": summaries, "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
