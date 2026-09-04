"""Validate and compare the causal vertical-hidden ablation."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from protocol import (
    BASELINE_LAST_10_ENERGY_PER_SITE,
    EXPECTED_PARAMETER_COUNT,
    MOSS_LAST_10_ENERGY_PER_SITE,
    STEPS,
    TRAIN_SAMPLES,
)


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
PARENT_RUN = (
    WORKSPACE
    / "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825"
    / "results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825/wide_sinekan"
)
MOSS_RUN = (
    WORKSPACE
    / "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk"
    / "results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825"
)
FIELDS = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "learning_rate",
    "step_seconds",
)
COLORS = {"moss": "#000000", "parent": "#D55E00", "variant": "#009E73"}
LABELS = {
    "moss": "Bare Moss H70",
    "parent": "Option 5 parent",
    "variant": "Option 5 + causal vertical hidden",
}


def configure_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 8,
            "axes.labelsize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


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
    if len(rows) != STEPS or [row["step"] for row in rows] != list(range(1, STEPS + 1)):
        raise RuntimeError(f"incomplete 500-step sequence in {path}")
    values = np.asarray([[row[field] for field in FIELDS[1:]] for row in rows])
    if not np.all(np.isfinite(values)) or np.any(values[:, -1] <= 0):
        raise RuntimeError(f"non-finite value or non-positive time in {path}")
    return rows


def summarize(name, rows, result):
    energies = np.asarray([row["energy_per_site"] for row in rows])
    logp = np.asarray([row["mean_log_probability"] for row in rows])
    seconds = np.asarray([row["step_seconds"] for row in rows])
    return {
        "model": name,
        "parameter_count": int(result["parameter_count"]),
        "training_rows": len(rows),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "last_50_sd_across_rows": float(np.std(energies[-50:], ddof=0)),
        "final_sampled_entropy_proxy_nats": float(-logp[-1]),
        "last_10_mean_sampled_entropy_proxy_nats": float(-np.mean(logp[-10:])),
        "training_seconds": float(np.sum(seconds)),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
    }


def rolling(values):
    return np.convolve(values, np.ones(10) / 10.0, mode="valid")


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


def individual_figure(rows, figures):
    steps = np.asarray([row["step"] for row in rows])
    energies = np.asarray([row["energy_per_site"] for row in rows])
    sem = np.asarray([row["energy_std_per_site"] for row in rows]) / math.sqrt(TRAIN_SAMPLES)
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.fill_between(
        steps, energies - sem, energies + sem,
        color=COLORS["variant"], alpha=0.16, linewidth=0,
        label="Within-step MC SEM",
    )
    ax.plot(steps, energies, color=COLORS["variant"], alpha=0.4, linewidth=0.75, label="Per-step energy")
    ax.plot(steps[9:], rolling(energies), color=COLORS["variant"], linewidth=1.8, label="10-step moving mean")
    ax.scatter([steps[-1]], [energies[-1]], color="black", s=18, zorder=5)
    ax.set(xlabel="Training step (energy sampled before update)", ylabel="Energy per site, E/N", xlim=(1, STEPS))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-01-vertical-hidden-energy-per-site-vs-step")


def comparison_figure(runs, figures):
    fig, ax = plt.subplots(figsize=(7.0, 4.0), constrained_layout=True)
    for name in ("moss", "parent", "variant"):
        rows = runs[name]
        steps = np.asarray([row["step"] for row in rows])
        energies = np.asarray([row["energy_per_site"] for row in rows])
        ax.plot(steps, energies, color=COLORS[name], alpha=0.15, linewidth=0.6)
        ax.plot(steps[9:], rolling(energies), color=COLORS[name], linewidth=1.8, label=LABELS[name])
    ax.axhline(MOSS_LAST_10_ENERGY_PER_SITE, color="#666666", linestyle=":", linewidth=0.9, label="Moss stage-1 gate")
    ax.set(xlabel="Training step", ylabel="Energy per site, E/N", xlim=(1, STEPS))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-02-parent-moss-energy-comparison")


def diagnostics_figure(runs, summaries, figures):
    fig, (entropy_ax, time_ax) = plt.subplots(1, 2, figsize=(7.2047, 3.25), constrained_layout=True)
    for name in ("moss", "parent", "variant"):
        entropy_ax.plot(
            [row["step"] for row in runs[name]],
            [-row["mean_log_probability"] for row in runs[name]],
            color=COLORS[name], linewidth=1.0, label=LABELS[name],
        )
    entropy_ax.set(xlabel="Training step", ylabel=r"Sampled entropy proxy, $-\langle\log P\rangle$", xlim=(1, STEPS))
    entropy_ax.grid(axis="y", alpha=0.25)
    entropy_ax.legend(loc="best")
    entropy_ax.text(0.01, 0.98, "a", transform=entropy_ax.transAxes, va="top", fontweight="bold")
    names = ("moss", "parent", "variant")
    seconds = [summaries[name]["training_seconds"] for name in names]
    bars = time_ax.bar(np.arange(3), seconds, color=[COLORS[name] for name in names], width=0.65)
    time_ax.set_xticks(np.arange(3), ["Moss", "Parent", "Vertical"])
    time_ax.set_ylabel("Recorded training time (s)")
    time_ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, seconds):
        time_ax.text(bar.get_x() + bar.get_width()/2, value, f"{value:.1f}", ha="center", va="bottom", fontsize=7)
    time_ax.text(0.01, 0.98, "b", transform=time_ax.transAxes, va="top", fontweight="bold")
    save_figure(fig, figures / "figure-03-concentration-and-training-time")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    configure_matplotlib()
    variant_protocol = json.loads((args.run_dir / "protocol.json").read_text())
    variant_result = json.loads((args.run_dir / "result.json").read_text())
    variant_rows = read_rows(args.run_dir / "training.csv")
    if variant_protocol["parameter_count"] != EXPECTED_PARAMETER_COUNT or variant_protocol["apply_marshall_sign"]:
        raise RuntimeError("variant protocol mismatch")
    if variant_result["training_rows"] != STEPS or not (args.run_dir / "checkpoint/model.index").is_file():
        raise RuntimeError("variant completion evidence missing")
    if not math.isclose(sum(row["step_seconds"] for row in variant_rows), variant_result["training_seconds"], abs_tol=1e-6):
        raise RuntimeError("variant timing mismatch")

    parent_rows = read_rows(PARENT_RUN / "training.csv")
    moss_rows = read_rows(MOSS_RUN / "training.csv")
    parent_result = json.loads((PARENT_RUN / "result.json").read_text())
    moss_result = json.loads((MOSS_RUN / "result.json").read_text())
    runs = {"moss": moss_rows, "parent": parent_rows, "variant": variant_rows}
    summaries = {
        "moss": summarize("moss", moss_rows, moss_result),
        "parent": summarize("parent", parent_rows, parent_result),
        "variant": summarize("vertical_hidden", variant_rows, variant_result),
    }
    comparison = {
        "primary_metric": "last_10_mean_energy_per_site",
        "variant_minus_parent": summaries["variant"]["last_10_mean_energy_per_site"] - summaries["parent"]["last_10_mean_energy_per_site"],
        "variant_minus_moss": summaries["variant"]["last_10_mean_energy_per_site"] - summaries["moss"]["last_10_mean_energy_per_site"],
        "beat_parent": summaries["variant"]["last_10_mean_energy_per_site"] < BASELINE_LAST_10_ENERGY_PER_SITE,
        "stage1_gate_beat_moss": summaries["variant"]["last_10_mean_energy_per_site"] < MOSS_LAST_10_ENERGY_PER_SITE,
        "seed_count_per_model": 1,
        "inferential_statistics": False,
    }
    output = args.run_dir / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    individual_figure(variant_rows, figures)
    comparison_figure(runs, figures)
    diagnostics_figure(runs, summaries, figures)
    write_csv(output / "summary.csv", [summaries[name] for name in ("moss", "parent", "variant")])
    combined = []
    for name in ("moss", "parent", "variant"):
        combined.extend({"model": name, **row} for row in runs[name])
    write_csv(output / "combined-training.csv", combined)
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    (output / "numeric-summary.json").write_text(json.dumps({"summaries": summaries, "comparison": comparison}, indent=2) + "\n")
    decision = "stage-1 gate passed" if comparison["stage1_gate_beat_moss"] else "stage-1 gate not passed; continue to the next isolated reason"
    (output / "analysis-report.md").write_text(
        f"""# Causal vertical-hidden ablation

The parameter-neutral vertical shortcut changed the parent last-10 energy by
`{comparison['variant_minus_parent']:+.10f}/site` and differs from Moss by
`{comparison['variant_minus_moss']:+.10f}/site`. Decision: **{decision}**.

| Model | Parameters | Final E/site | Best E/site | Last-10 mean | Entropy proxy | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Moss | {summaries['moss']['parameter_count']:,} | {summaries['moss']['final_energy_per_site']:.10f} | {summaries['moss']['best_energy_per_site']:.10f} | {summaries['moss']['last_10_mean_energy_per_site']:.10f} | {summaries['moss']['final_sampled_entropy_proxy_nats']:.3f} | {summaries['moss']['training_seconds']:.3f} |
| Parent | {summaries['parent']['parameter_count']:,} | {summaries['parent']['final_energy_per_site']:.10f} | {summaries['parent']['best_energy_per_site']:.10f} | {summaries['parent']['last_10_mean_energy_per_site']:.10f} | {summaries['parent']['final_sampled_entropy_proxy_nats']:.3f} | {summaries['parent']['training_seconds']:.3f} |
| Vertical hidden | {summaries['variant']['parameter_count']:,} | {summaries['variant']['final_energy_per_site']:.10f} | {summaries['variant']['best_energy_per_site']:.10f} | {summaries['variant']['last_10_mean_energy_per_site']:.10f} | {summaries['variant']['final_sampled_entropy_proxy_nats']:.3f} | {summaries['variant']['training_seconds']:.3f} |

One seed and correlated training rows support descriptive screening only. No
independent post-checkpoint evaluation was performed.
"""
    )
    (output / "stats-appendix.md").write_text(
        """# Statistical appendix

- Independent seeds per model: 1.
- Sequential rows per model: 500 correlated optimizer states.
- Samples per update: 100.
- Primary metric: last-10 mean training energy/site.
- Figure ribbon: within-step Monte Carlo SEM, not seed uncertainty.
- Rows excluded/downsampled: none.
- Inferential tests: none.
"""
    )
    (output / "FIGURE_CONTRACT.md").write_text(
        """# Figure contract

- Core conclusion: test whether one parameter-neutral causal vertical hidden path improves Option 5 and passes the bare Moss gate.
- Archetype: quantitative energy comparison with concentration/timing diagnostics.
- Backend: Python/matplotlib only.
- Data: all 500 rows per locked run; no filtering or downsampling.
- Exports: editable SVG/PDF and 600 dpi PNG/TIFF near double-column width.
- Risk: one seed and no independent checkpoint evaluation.
"""
    )
    (output / "FIGURE_QA.md").write_text(
        """# Figure QA

- Reuse level: structural adaptation of the locked comparison format.
- Mapping: `step` to x; `energy_per_site` to y; `energy_std_per_site/sqrt(100)` to within-step SEM; negative `mean_log_probability` to sampled entropy proxy; `step_seconds` to timing.
- Inclusion: 500/500 rows per model; no filtering or downsampling.
- Transformations: ten-step arithmetic moving mean for display only.
- Interpretation: descriptive one-seed screen; no inferential ranking.
- Outputs: SVG, PDF, 600 dpi PNG, and 600 dpi compressed TIFF.
"""
    )
    print(json.dumps({"summaries": summaries, "comparison": comparison}, indent=2))


if __name__ == "__main__":
    main()
