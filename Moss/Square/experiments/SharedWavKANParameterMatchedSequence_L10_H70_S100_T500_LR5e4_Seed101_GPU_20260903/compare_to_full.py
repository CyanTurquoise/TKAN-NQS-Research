"""Compare shared-WavKAN arms with the preceding full per-edge sequence."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parent
FULL_PROJECT = (
    PROJECT.parent
    / "WavKANComponentSequence_L10_H70_S100_T500_LR5e4_Seed101_GPU_20260903"
)
FULL_RUN = (
    FULL_PROJECT
    / "results/moss_wavkan_component_sequence_l10_h70_seed101_gpu1_20260903"
)
ARMS = (
    "wavkan_candidate_W",
    "wavkan_update_Wg",
    "wavkan_carry_Wmerge",
)
PLACEMENTS = {
    "wavkan_candidate_W": "Candidate W",
    "wavkan_update_Wg": "Update Wg",
    "wavkan_carry_Wmerge": "Carry Wmerge",
}
FIGURE_WIDTH_INCHES = 188.0 / 25.4


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-run", type=Path, required=True)
    parser.add_argument("--full-run", type=Path, default=FULL_RUN)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_analysis(run_root):
    analysis = run_root / "analysis"
    numeric_path = analysis / "numeric-summary.json"
    contrasts_path = analysis / "direct-to-original-contrasts.json"
    numeric = json.loads(numeric_path.read_text())["summaries"]
    contrasts = {
        row["variant_arm"]: row
        for row in json.loads(contrasts_path.read_text())["contrasts"]
    }
    if set(contrasts) != set(ARMS):
        raise RuntimeError(f"unexpected arms in {contrasts_path}")
    return numeric, contrasts, {
        str(numeric_path): sha256(numeric_path),
        str(contrasts_path): sha256(contrasts_path),
    }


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


def configure_plotting():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def main():
    args = parse_args()
    shared_run = args.shared_run.resolve()
    full_run = args.full_run.resolve()
    output = (args.output or (shared_run / "analysis")).resolve()
    full_numeric, full_contrasts, full_hashes = load_analysis(full_run)
    shared_numeric, shared_contrasts, shared_hashes = load_analysis(shared_run)
    rows = []
    for arm in ARMS:
        full = full_numeric[arm]
        shared = shared_numeric[arm]
        full_effect = full_contrasts[arm]["last_10_mean_energy_per_site_difference"]
        shared_effect = shared_contrasts[arm]["last_10_mean_energy_per_site_difference"]
        rows.append(
            {
                "arm": arm,
                "placement": PLACEMENTS[arm],
                "full_parameter_count": full["parameter_count"],
                "shared_parameter_count": shared["parameter_count"],
                "parameter_reduction": full["parameter_count"] - shared["parameter_count"],
                "parameter_reduction_fraction": 1.0
                - shared["parameter_count"] / full["parameter_count"],
                "full_last_10_energy_per_site": full["last_10_mean_energy_per_site"],
                "shared_last_10_energy_per_site": shared["last_10_mean_energy_per_site"],
                "full_last_10_effect_vs_own_control": full_effect,
                "shared_last_10_effect_vs_own_control": shared_effect,
                "shared_minus_full_effect": shared_effect - full_effect,
                "full_post_trace_step_seconds": full["post_trace_mean_step_seconds"],
                "shared_post_trace_step_seconds": shared["post_trace_mean_step_seconds"],
                "shared_over_full_step_time": shared["post_trace_mean_step_seconds"]
                / full["post_trace_mean_step_seconds"],
            }
        )
    write_csv(output / "full-vs-shared-summary.csv", rows)
    payload = {
        "comparison": (
            "full per-edge WavKAN versus per-output shared scale/translation; "
            "primary cross-run metric is each arm's last-10 delta versus its own fresh control"
        ),
        "training_seeds_per_arm": 1,
        "inferential_statistics_performed": False,
        "input_hashes": {**full_hashes, **shared_hashes},
        "script_sha256": sha256(Path(__file__)),
        "rows": rows,
    }
    (output / "full-vs-shared-summary.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )

    configure_plotting()
    positions = np.arange(len(ARMS))
    width = 0.34
    fig, (effect_ax, parameter_ax) = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH_INCHES, 3.5), constrained_layout=True
    )
    full_effects = [row["full_last_10_effect_vs_own_control"] for row in rows]
    shared_effects = [row["shared_last_10_effect_vs_own_control"] for row in rows]
    effect_ax.bar(
        positions - width / 2,
        full_effects,
        width,
        color="#9CA3AF",
        label="Full per-edge WavKAN",
    )
    effect_ax.bar(
        positions + width / 2,
        shared_effects,
        width,
        color="#0072B2",
        label="Shared scale/translation",
    )
    effect_ax.axhline(0.0, color="#111827", linewidth=0.9)
    effect_ax.set_xticks(positions, [row["placement"] for row in rows])
    effect_ax.set_ylabel(r"Last-10 $\Delta E/N$ vs own Moss control")
    effect_ax.grid(axis="y", alpha=0.20)
    effect_ax.legend(loc="upper left")
    effect_ax.text(0.01, 0.98, "a", transform=effect_ax.transAxes, va="top", fontweight="bold", fontsize=8)

    full_parameters = np.asarray([row["full_parameter_count"] for row in rows]) / 1000.0
    shared_parameters = np.asarray([row["shared_parameter_count"] for row in rows]) / 1000.0
    parameter_ax.bar(
        positions - width / 2,
        full_parameters,
        width,
        color="#9CA3AF",
        label="Full per-edge WavKAN",
    )
    parameter_ax.bar(
        positions + width / 2,
        shared_parameters,
        width,
        color="#0072B2",
        label="Shared scale/translation",
    )
    parameter_ax.axhline(60.344, color="#111827", linestyle=(0, (3, 3)), linewidth=0.9, label="Original Moss")
    parameter_ax.set_xticks(positions, [row["placement"] for row in rows])
    parameter_ax.set_ylabel("Trainable parameters (thousands)")
    parameter_ax.grid(axis="y", alpha=0.20)
    parameter_ax.legend(loc="upper right")
    parameter_ax.text(0.01, 0.98, "b", transform=parameter_ax.transAxes, va="top", fontweight="bold", fontsize=8)
    save_figure(fig, output / "figures/figure-06-full-vs-shared")

    report = """# Full versus shared-WavKAN comparison

The primary cross-experiment quantity is each variant's last-10 energy difference
from the fresh original Moss control in the same sequence. This avoids treating
small stochastic differences between the two separately run controls as a
WavKAN-sharing effect.

| Placement | Full delta E/N | Shared delta E/N | Shared minus full effect | Parameter reduction |
| --- | ---: | ---: | ---: | ---: |
"""
    for row in rows:
        report += (
            f"| {row['placement']} | {row['full_last_10_effect_vs_own_control']:+.8f} | "
            f"{row['shared_last_10_effect_vs_own_control']:+.8f} | "
            f"{row['shared_minus_full_effect']:+.8f} | "
            f"{row['parameter_reduction']:,} ({100*row['parameter_reduction_fraction']:.2f}%) |\n"
        )
    report += """

Negative energy differences are better. Sharing preserves the candidate and
update improvements under a near-Moss parameter count, but reverses the carry
effect in this one-seed finite-budget comparison. This is descriptive and does
not establish a seed-general ranking.
"""
    (output / "full-vs-shared-report.md").write_text(report)
    print(f"FULL_SHARED_COMPARISON_DONE output={output}")


if __name__ == "__main__":
    main()
