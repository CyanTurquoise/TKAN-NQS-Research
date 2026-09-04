"""Re-render summary figures with compact, non-overlapping category labels."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARMS = (
    "original_moss_h70",
    "wavkan_candidate_W",
    "wavkan_update_Wg",
    "wavkan_carry_Wmerge",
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
FIGURE_WIDTH_INCHES = 188.0 / 25.4


def configure_plotting():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.2,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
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


def panel_label(axis, label):
    axis.text(
        0.01,
        0.98,
        label,
        transform=axis.transAxes,
        va="top",
        fontweight="bold",
        fontsize=8,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    args = parser.parse_args()
    analysis = args.analysis.resolve()
    figures = analysis / "figures"
    summaries = json.loads((analysis / "numeric-summary.json").read_text())[
        "summaries"
    ]
    rows = {arm: [] for arm in ARMS}
    with (analysis / "combined-training.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows[row["arm"]].append(
                (int(row["step"]), float(row["step_seconds"]))
            )
    if any(len(rows[arm]) != 500 for arm in ARMS):
        raise RuntimeError("summary re-render requires 500 rows per arm")
    if any(np.any(np.asarray(rows[arm])[:, 1] <= 0.0) for arm in ARMS):
        raise RuntimeError("log-scale timing panel requires positive step times")

    configure_plotting()
    fig, (curve_axis, total_axis) = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH_INCHES, 3.5), constrained_layout=True
    )
    for arm in ARMS:
        values = np.asarray(rows[arm])
        curve_axis.plot(
            values[:, 0], values[:, 1], color=COLORS[arm], linewidth=0.8, label=LABELS[arm]
        )
    curve_axis.set_yscale("log")
    curve_axis.set_xlim(1, 500)
    curve_axis.set_xlabel("Training step")
    curve_axis.set_ylabel("Step time (s; log scale)")
    curve_axis.grid(True, which="both", alpha=0.20)
    curve_axis.legend(loc="upper right")
    positions = np.arange(len(ARMS))
    totals = [summaries[arm]["recorded_training_seconds"] for arm in ARMS]
    bars = total_axis.bar(
        positions, totals, color=[COLORS[arm] for arm in ARMS], width=0.66
    )
    bars[2].set_hatch("//")
    bars[3].set_hatch("xx")
    total_axis.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    total_axis.set_ylabel("Recorded training time (s)")
    total_axis.grid(axis="y", alpha=0.20)
    for arm, bar, total in zip(ARMS, bars, totals):
        median = summaries[arm]["post_trace_median_step_seconds"]
        total_axis.text(
            bar.get_x() + bar.get_width() / 2,
            total,
            f"{total:.1f}s\n({median:.3f}s/step)",
            ha="center",
            va="bottom",
            fontsize=5.8,
        )
    total_axis.set_ylim(top=max(totals) * 1.20)
    total_axis.text(
        0.13,
        0.98,
        "Update resumed at step 301; carry had late external GPU contention",
        transform=total_axis.transAxes,
        va="top",
        fontsize=5.6,
    )
    panel_label(curve_axis, "a")
    panel_label(total_axis, "b")
    save_figure(fig, figures / "figure-04-training-time")

    fig, (parameter_axis, energy_axis) = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH_INCHES, 3.5), constrained_layout=True
    )
    counts = [summaries[arm]["parameter_count"] for arm in ARMS]
    energies = [summaries[arm]["last_10_mean_energy_per_site"] for arm in ARMS]
    bars = parameter_axis.bar(
        positions,
        np.asarray(counts) / 1000.0,
        color=[COLORS[arm] for arm in ARMS],
        width=0.66,
    )
    parameter_axis.axhline(
        summaries[ARMS[0]]["parameter_count"] / 1000.0,
        color=COLORS[ARMS[0]],
        linestyle=(0, (3, 3)),
        linewidth=0.9,
    )
    parameter_axis.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    parameter_axis.set_ylabel("Trainable parameters (thousands)")
    parameter_axis.grid(axis="y", alpha=0.20)
    for bar, count in zip(bars, counts):
        parameter_axis.text(
            bar.get_x() + bar.get_width() / 2,
            count / 1000.0,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=5.8,
        )
    energy_axis.scatter(
        positions, energies, c=[COLORS[arm] for arm in ARMS], s=38, zorder=3
    )
    energy_axis.axhline(
        -0.25, color="#8B1E3F", linestyle=(0, (4, 3)), linewidth=1.0
    )
    energy_axis.set_xlim(-0.28, len(ARMS) - 0.72)
    energy_axis.set_xticks(positions, [SHORT_LABELS[arm] for arm in ARMS])
    energy_axis.set_ylabel(r"Last-10 mean $E/N$")
    energy_axis.grid(axis="y", alpha=0.20)
    for position, energy in zip(positions, energies):
        energy_axis.annotate(
            f"{energy:.4f}",
            (position, energy),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=5.8,
        )
    panel_label(parameter_axis, "a")
    panel_label(energy_axis, "b")
    save_figure(fig, figures / "figure-05-parameter-budget-and-outcome")
    print(f"SUMMARY_FIGURES_RERENDERED analysis={analysis}")


if __name__ == "__main__":
    main()
