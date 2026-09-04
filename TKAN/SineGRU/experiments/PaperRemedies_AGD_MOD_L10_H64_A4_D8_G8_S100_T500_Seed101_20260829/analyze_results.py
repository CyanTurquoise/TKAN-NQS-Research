"""Compare the matched baseline, AGD, and square-modulus experiments."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parent
SINEGRU = PROJECT.parents[1]
BASELINE_RUN = (
    SINEGRU
    / "experiments/L10_H64_A4_D8_G8_S100_T500_LR5e4_Seed101_GPU_20260829"
    / "results/l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260829"
)
MODELS = ("baseline", "agd", "modulus")
LABELS = {
    "baseline": "Baseline softmax + Adam",
    "agd": "AGD unique-support weighting",
    "modulus": "Square-modulus output",
}
COLORS = {
    "baseline": "#000000",
    "agd": "#0072B2",
    "modulus": "#D55E00",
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


def rolling(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def duration(seconds):
    minutes, seconds = divmod(seconds, 60.0)
    return f"{int(minutes)} min {seconds:.1f} s"


def summarize(model_name, rows, result, diagnostics):
    energies = np.asarray([row["energy_per_site"] for row in rows])
    entropy = np.asarray([-row["mean_log_probability"] for row in rows])
    gradients = np.asarray([row["gradient_global_norm"] for row in rows])
    seconds = np.asarray([row["step_seconds"] for row in rows])
    unique = np.asarray(
        [row.get("unique_configuration_count", np.nan) for row in rows]
    )
    return {
        "model": model_name,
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
        "final_entropy_proxy_nats": float(entropy[-1]),
        "last_50_median_entropy_proxy_nats": float(np.median(entropy[-50:])),
        "maximum_gradient_norm": float(np.max(gradients)),
        "maximum_gradient_step": int(np.argmax(gradients) + 1),
        "last_50_mean_unique_configurations": (
            None if np.all(np.isnan(unique)) else float(np.nanmean(unique[-50:]))
        ),
        "training_seconds": float(result["training_seconds"]),
        "training_duration": duration(float(result["training_seconds"])),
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
        "diagnostic_unique_configurations": diagnostics[
            "unique_configurations"
        ],
        "diagnostic_exact_neel_fraction": diagnostics["exact_neel_fraction"],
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
        "baseline": BASELINE_RUN,
        "agd": args.run_root / "agd",
        "modulus": args.run_root / "modulus",
    }
    rows = {
        name: read_rows(path / "training.csv")
        for name, path in run_paths.items()
    }
    results = {
        name: json.loads((path / "result.json").read_text())
        for name, path in run_paths.items()
    }
    baseline_diagnostic_payload = json.loads(
        (args.run_root / "baseline_checkpoint_diagnostics.json").read_text()
    )
    diagnostics = {
        "baseline": baseline_diagnostic_payload["diagnostics"],
        "agd": json.loads(
            (run_paths["agd"] / "checkpoint_diagnostics.json").read_text()
        ),
        "modulus": json.loads(
            (run_paths["modulus"] / "checkpoint_diagnostics.json").read_text()
        ),
    }
    for name in MODELS:
        if len(rows[name]) != 500:
            raise RuntimeError(f"{name} does not contain 500 rows")
        if [row["step"] for row in rows[name]] != list(range(1, 501)):
            raise RuntimeError(f"{name} step sequence is incomplete")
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
    comparisons = {}
    for name in ("agd", "modulus"):
        comparisons[name] = {
            "last_10_delta_vs_baseline": (
                summaries[name]["last_10_mean_energy_per_site"]
                - summaries["baseline"]["last_10_mean_energy_per_site"]
            ),
            "last_50_delta_vs_baseline": (
                summaries[name]["last_50_mean_energy_per_site"]
                - summaries["baseline"]["last_50_mean_energy_per_site"]
            ),
            "diagnostic_energy_delta_vs_baseline": (
                summaries[name]["diagnostic_energy_per_site"]
                - summaries["baseline"]["diagnostic_energy_per_site"]
            ),
            "training_time_ratio_vs_baseline": (
                summaries[name]["training_seconds"]
                / summaries["baseline"]["training_seconds"]
            ),
            "descriptive_last_10_improvement": (
                summaries[name]["last_10_mean_energy_per_site"]
                < summaries["baseline"]["last_10_mean_energy_per_site"]
            ),
        }
    output = args.run_root / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True)
    configure_matplotlib()

    fig, ax = plt.subplots(figsize=(7.0, 4.3), constrained_layout=True)
    for name in MODELS:
        steps = np.asarray([row["step"] for row in rows[name]])
        energies = np.asarray([row["energy_per_site"] for row in rows[name]])
        ax.plot(
            steps,
            energies,
            color=COLORS[name],
            alpha=0.18,
            linewidth=0.65,
        )
        ax.plot(
            steps[9:],
            rolling(energies),
            color=COLORS[name],
            linewidth=1.9,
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
            linewidth=1.15,
            label=LABELS[name],
        )
    ax.set_xlabel("Training step")
    ax.set_ylabel(r"Sampled entropy proxy, $-\langle\log P\rangle$")
    ax.set_xlim(1, 500)
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-02-entropy-proxy-comparison")

    fig, (total_ax, median_ax) = plt.subplots(
        1,
        2,
        figsize=(7.0, 3.4),
        constrained_layout=True,
    )
    positions = np.arange(3)
    total_values = [summaries[name]["training_seconds"] for name in MODELS]
    median_values = [
        summaries[name]["post_trace_median_step_seconds"] for name in MODELS
    ]
    total_ax.bar(
        positions,
        total_values,
        color=[COLORS[name] for name in MODELS],
    )
    total_ax.set_xticks(positions, ["Baseline", "AGD", "MOD"])
    total_ax.set_ylabel("Recorded 500-step time (s)")
    total_ax.grid(axis="y", alpha=0.25)
    median_ax.bar(
        positions,
        median_values,
        color=[COLORS[name] for name in MODELS],
    )
    median_ax.set_xticks(positions, ["Baseline", "AGD", "MOD"])
    median_ax.set_ylabel("Median post-trace step time (s)")
    median_ax.grid(axis="y", alpha=0.25)
    save_figure(fig, figures / "figure-03-training-time-comparison")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), constrained_layout=True)
    offdiag = [
        summaries[name]["diagnostic_offdiagonal_real_per_site"]
        for name in MODELS
    ]
    ratios = [
        summaries[name]["diagnostic_mean_ratio_magnitude"]
        for name in MODELS
    ]
    neel = [
        summaries[name]["diagnostic_exact_neel_fraction"]
        for name in MODELS
    ]
    for ax, values, ylabel in (
        (axes[0], offdiag, "Off-diagonal E/N"),
        (axes[1], ratios, "Mean connected ratio"),
        (axes[2], neel, "Exact Néel fraction"),
    ):
        ax.bar(positions, values, color=[COLORS[name] for name in MODELS])
        ax.set_xticks(positions, ["Base", "AGD", "MOD"])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    axes[1].set_yscale("log")
    save_figure(fig, figures / "figure-04-checkpoint-mechanism-comparison")

    output.mkdir(exist_ok=True)
    summary_rows = [summaries[name] for name in MODELS]
    write_csv(output / "numeric-summary.csv", summary_rows)
    (output / "numeric-summary.json").write_text(
        json.dumps(
            {"summaries": summaries, "comparisons": comparisons},
            indent=2,
        )
        + "\n"
    )
    combined = []
    for name in MODELS:
        for row in rows[name]:
            combined.append(
                {
                    "model": name,
                    "step": row["step"],
                    "energy_per_site": row["energy_per_site"],
                    "energy_std_per_site": row["energy_std_per_site"],
                    "entropy_proxy_nats": -row["mean_log_probability"],
                    "gradient_global_norm": row["gradient_global_norm"],
                    "step_seconds": row["step_seconds"],
                    "unique_configuration_count": row.get(
                        "unique_configuration_count",
                        "",
                    ),
                }
            )
    write_csv(output / "combined-training.csv", combined)
    (output / "comparison.json").write_text(
        json.dumps(comparisons, indent=2) + "\n"
    )
    agd_decision = (
        "lower"
        if comparisons["agd"]["descriptive_last_10_improvement"]
        else "not lower"
    )
    mod_decision = (
        "lower"
        if comparisons["modulus"]["descriptive_last_10_improvement"]
        else "not lower"
    )
    (output / "analysis-report.md").write_text(
        f"""# Paper-remedy comparison for periodic SineGRU

## Analysis question

Under the same L10, H64, A4, D8, G8, 100-sample, 500-step, Adam 5e-4,
seed-101, learned-complex-phase, no-Marshall/U1/C4v/parity protocol, do the
paper-derived AGD and square-modulus interventions avoid the baseline's
configuration collapse and lower ordinary sampled energy per site?

| Model | Final E/N | Best E/N | Last-10 E/N | Last-50 E/N | Diagnostic E/N | Offdiag E/N | Ratio | Néel fraction | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | {summaries['baseline']['final_energy_per_site']:.9f} | {summaries['baseline']['best_energy_per_site']:.9f} | {summaries['baseline']['last_10_mean_energy_per_site']:.9f} | {summaries['baseline']['last_50_mean_energy_per_site']:.9f} | {summaries['baseline']['diagnostic_energy_per_site']:.9f} | {summaries['baseline']['diagnostic_offdiagonal_real_per_site']:.9f} | {summaries['baseline']['diagnostic_mean_ratio_magnitude']:.3e} | {summaries['baseline']['diagnostic_exact_neel_fraction']:.3f} | {summaries['baseline']['training_seconds']:.3f} |
| AGD | {summaries['agd']['final_energy_per_site']:.9f} | {summaries['agd']['best_energy_per_site']:.9f} | {summaries['agd']['last_10_mean_energy_per_site']:.9f} | {summaries['agd']['last_50_mean_energy_per_site']:.9f} | {summaries['agd']['diagnostic_energy_per_site']:.9f} | {summaries['agd']['diagnostic_offdiagonal_real_per_site']:.9f} | {summaries['agd']['diagnostic_mean_ratio_magnitude']:.3e} | {summaries['agd']['diagnostic_exact_neel_fraction']:.3f} | {summaries['agd']['training_seconds']:.3f} |
| MOD | {summaries['modulus']['final_energy_per_site']:.9f} | {summaries['modulus']['best_energy_per_site']:.9f} | {summaries['modulus']['last_10_mean_energy_per_site']:.9f} | {summaries['modulus']['last_50_mean_energy_per_site']:.9f} | {summaries['modulus']['diagnostic_energy_per_site']:.9f} | {summaries['modulus']['diagnostic_offdiagonal_real_per_site']:.9f} | {summaries['modulus']['diagnostic_mean_ratio_magnitude']:.3e} | {summaries['modulus']['diagnostic_exact_neel_fraction']:.3f} | {summaries['modulus']['training_seconds']:.3f} |

AGD's last-10 mean is **{agd_decision}** than the baseline by
`{comparisons['agd']['last_10_delta_vs_baseline']:+.9f}/site`. The modulus
arm is **{mod_decision}** than the baseline by
`{comparisons['modulus']['last_10_delta_vs_baseline']:+.9f}/site`.

## Claim candidates

- Claim: AGD changed the one-seed finite-budget endpoint relative to the matched
  baseline.
  - Source evidence: complete 500-row curves, checkpoint diagnostics, and the
    exact numerical delta above.
  - Allowed wording: descriptive result under this derived 100-draw AGD
    adaptation.
  - Forbidden stronger wording: validation or refutation of the AGD paper,
    which used up to 1e12 nominal draws and a much longer schedule.
  - Uncertainty: one seed and exploratory cross-paper adaptation.
  - Decision: keep as a bounded diagnostic.

- Claim: Replacing softmax with square-modulus normalization changed the
  one-seed endpoint relative to baseline.
  - Source evidence: parameter-matched complete curves and diagnostics.
  - Allowed wording: model-specific Adam ablation of the paper's probability map.
  - Forbidden stronger wording: general conclusion about modulus VMC, which the
    paper reports only preliminarily in specific initialization/SR regimes.
  - Uncertainty: one seed and unchanged Glorot initialization.
  - Decision: keep as a bounded diagnostic.
"""
    )
    (output / "stats-appendix.md").write_text(
        """# Statistical appendix

- Independent seeds per arm: 1.
- Sequential rows per arm: 500 correlated optimizer states.
- Samples per update: 100 raw ancestral draws.
- Primary descriptive metric: last-10 ordinary sampled energy/site.
- Supporting metrics: last-50 mean, entropy proxy, checkpoint connected-state
  ratio, off-diagonal energy, exact Néel fraction, and runtime.
- Inferential tests, confidence intervals, and architecture-level effect sizes:
  not valid with one seed per arm.
- AGD paper-scale mismatch: this adaptation uses 100 draws rather than the
  paper's compressed 1e12 nominal draws.
- MOD scope mismatch: this test uses 2D periodic Adam with unchanged Glorot
  initialization; the paper's MOD VMC evidence is preliminary and regime-specific.
"""
    )
    (output / "figure-catalog.md").write_text(
        """# Figure catalog

## Figure 1: Energy per site comparison
- Purpose: test whether either paper remedy sustainably lowers ordinary sampled
  energy versus the matched baseline.
- Data: all 500 rows per arm; raw curves plus 10-step moving means.
- Interpretation rule: use tail means, not isolated minima.

## Figure 2: Entropy proxy comparison
- Purpose: test whether the remedies delay or prevent probability-support
  collapse.
- Data: negative mean log probability for each sampled training batch.
- Caveat: this is a self-sampled entropy proxy, not exact wavefunction entropy.

## Figure 3: Training-time comparison
- Purpose: quantify total and steady-state compute costs.
- Data: synchronized step timings; first step includes TensorFlow tracing.

## Figure 4: Checkpoint mechanism comparison
- Purpose: distinguish energy changes caused by connected amplitudes from a
  classical Néel diagonal endpoint.
- Data: matched 100-sample, seed-1901 post-checkpoint diagnostics.
- Caveat: one diagnostic batch per one-seed checkpoint.
"""
    )
    print(json.dumps({"summaries": summaries, "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
