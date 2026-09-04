"""Descriptive energy and timing comparison for option 5."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parent
REFERENCE_RUN = (
    PROJECT.parent
    / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
    / "results/l10_h128_s100_t200_seed101_20260820/option_05_wide_sine"
)
OUTPUT = PROJECT / "analysis-output"
FIGURES = OUTPUT / "figures"

TRAINING_COLUMNS = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "learning_rate",
    "step_seconds",
)

STYLES = {
    "chunked": {
        "label": "Former chunked option 5",
        "color": "#0072B2",
        "linestyle": "--",
    },
    "no_chunk": {
        "label": "Full-batch option 5",
        "color": "#D55E00",
        "linestyle": "-",
    },
}


def configure_matplotlib():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def read_json(path):
    with path.open() as handle:
        return json.load(handle)


def read_training(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == TRAINING_COLUMNS
        rows = []
        for raw in reader:
            row = {key: float(raw[key]) for key in TRAINING_COLUMNS}
            row["step"] = int(row["step"])
            rows.append(row)
    assert len(rows) == 200
    assert [row["step"] for row in rows] == list(range(1, 201))
    assert all(math.isfinite(value) for row in rows for value in row.values())
    return rows


def load_run(path):
    result_path = path / "result.json"
    training_path = path / "training.csv"
    checkpoint_index = path / "checkpoint/model.index"
    checkpoint_data = sorted((path / "checkpoint").glob("model.data-*"))
    assert result_path.is_file()
    assert training_path.is_file()
    assert checkpoint_index.is_file()
    assert checkpoint_data
    rows = read_training(training_path)
    result = read_json(result_path)
    assert result["training_rows"] == 200
    assert result["evaluation_performed"] is False
    return {
        "path": path,
        "rows": rows,
        "result": result,
        "training_sha256": hashlib.sha256(training_path.read_bytes()).hexdigest(),
    }


def summarize(name, run):
    energy = np.asarray([row["energy_per_site"] for row in run["rows"]])
    seconds = np.asarray([row["step_seconds"] for row in run["rows"]])
    return {
        "implementation": name,
        "parameter_count": int(run["result"]["parameter_count"]),
        "seed_count": 1,
        "training_rows": 200,
        "first_energy_per_site": float(energy[0]),
        "final_energy_per_site": float(energy[-1]),
        "best_energy_per_site": float(np.min(energy)),
        "trailing_10_mean_energy_per_site": float(np.mean(energy[-10:])),
        "trailing_10_sd_across_rows": float(np.std(energy[-10:], ddof=0)),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "training_seconds": float(np.sum(seconds)),
        "wall_seconds": float(run["result"]["wall_seconds"]),
    }


def rolling(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def make_main_figure(runs, summaries):
    configure_matplotlib()
    fig, (energy_ax, time_ax) = plt.subplots(
        1,
        2,
        figsize=(7.2047, 3.25),
        gridspec_kw={"width_ratios": (2.45, 1.0)},
        constrained_layout=True,
    )

    for name in ("chunked", "no_chunk"):
        style = STYLES[name]
        rows = runs[name]["rows"]
        steps = np.asarray([row["step"] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        energy_ax.plot(
            steps,
            energy,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=0.75,
            alpha=0.32,
        )
        energy_ax.plot(
            steps[9:],
            rolling(energy),
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.8,
            label=style["label"],
        )

    energy_ax.set_xlabel("Training step")
    energy_ax.set_ylabel("Mean local energy per site")
    energy_ax.set_xlim(1, 200)
    energy_ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    energy_ax.legend(loc="best")
    energy_ax.text(
        0.01,
        0.98,
        "a",
        transform=energy_ax.transAxes,
        va="top",
        fontweight="bold",
        fontsize=9,
    )

    names = ("chunked", "no_chunk")
    minutes = [summaries[name]["training_seconds"] / 60.0 for name in names]
    bars = time_ax.bar(
        np.arange(2),
        minutes,
        color=[STYLES[name]["color"] for name in names],
        width=0.62,
    )
    time_ax.set_xticks(np.arange(2), ["Chunked", "Full batch"])
    time_ax.set_ylabel("Recorded training time (min)")
    time_ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    for bar, value in zip(bars, minutes):
        time_ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    speedup = summaries["chunked"]["training_seconds"] / summaries["no_chunk"]["training_seconds"]
    time_ax.text(
        0.5,
        0.96,
        f"{speedup:.2f}× speedup",
        transform=time_ax.transAxes,
        ha="center",
        va="top",
        fontweight="bold",
    )
    time_ax.text(
        0.01,
        0.98,
        "b",
        transform=time_ax.transAxes,
        va="top",
        fontweight="bold",
        fontsize=9,
    )
    save_figure(fig, FIGURES / "figure-01-energy-and-total-time")


def make_timing_figure(runs):
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(7.2047, 3.0), constrained_layout=True)
    for name in ("chunked", "no_chunk"):
        style = STYLES[name]
        rows = runs[name]["rows"]
        ax.plot(
            [row["step"] for row in rows],
            [row["step_seconds"] for row in rows],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.0,
            label=style["label"],
        )
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Step time (s, log scale)")
    ax.set_xlim(1, 200)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    ax.legend(loc="best")
    save_figure(fig, FIGURES / "figure-02-step-time")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_reports(runs, summaries):
    chunked = summaries["chunked"]
    full = summaries["no_chunk"]
    tail_delta = full["trailing_10_mean_energy_per_site"] - chunked["trailing_10_mean_energy_per_site"]
    final_delta = full["final_energy_per_site"] - chunked["final_energy_per_site"]
    speedup = chunked["training_seconds"] / full["training_seconds"]
    step_speedup = chunked["post_trace_mean_step_seconds"] / full["post_trace_mean_step_seconds"]

    comparison = {
        "comparison": "option05_chunked_vs_full_batch",
        "seed_count_per_implementation": 1,
        "final_energy_delta_no_chunk_minus_chunked": final_delta,
        "trailing_10_energy_delta_no_chunk_minus_chunked": tail_delta,
        "training_time_speedup_chunked_over_no_chunk": speedup,
        "post_trace_step_speedup_chunked_over_no_chunk": step_speedup,
        "inferential_statistics": False,
    }
    (OUTPUT / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    write_csv(OUTPUT / "comparison-summary.csv", [chunked, full])

    combined = []
    for name in ("chunked", "no_chunk"):
        for row in runs[name]["rows"]:
            combined.append({"implementation": name, **row})
    write_csv(OUTPUT / "combined-training.csv", combined)

    report = f"""# Option-5 chunking comparison

## Analysis question

Under the same L10, H128, 100-sample, 200-step, learning-rate `5e-4`, seed-101
protocol, how does evaluating every sample and bond together affect option-5
energy optimization and recorded training time?

## Evidence boundary

There is one stochastic trajectory per implementation. Training rows are ordered,
autocorrelated optimizer states rather than independent replicates. Results are
descriptive; no significance test or across-seed confidence interval is valid.

## Descriptive results

| Implementation | Final E/site | Best E/site | Last-10 mean | Total time (s) | Post-trace s/step |
|---|---:|---:|---:|---:|---:|
| Former chunked | {chunked['final_energy_per_site']:.8f} | {chunked['best_energy_per_site']:.8f} | {chunked['trailing_10_mean_energy_per_site']:.8f} | {chunked['training_seconds']:.2f} | {chunked['post_trace_mean_step_seconds']:.4f} |
| Full batch | {full['final_energy_per_site']:.8f} | {full['best_energy_per_site']:.8f} | {full['trailing_10_mean_energy_per_site']:.8f} | {full['training_seconds']:.2f} | {full['post_trace_mean_step_seconds']:.4f} |

- Full-batch minus chunked final energy: `{final_delta:+.8f}/site`.
- Full-batch minus chunked last-10 mean: `{tail_delta:+.8f}/site`.
- Recorded total-time speedup: `{speedup:.3f}x`.
- Mean post-trace step-time speedup: `{step_speedup:.3f}x`.

## Claim candidate

- Allowed wording: in seed 101 under this locked protocol, full-batch evaluation
  changed the observed energy trajectory by the reported descriptive amount and
  changed recorded training time by the reported factor.
- Forbidden wording: removing chunking significantly improves energy or is always
  faster for arbitrary lattice sizes, sample counts, hardware, or seeds.
- Next check: repeat both implementations across predeclared seeds using identical
  hardware and process isolation.
"""
    (OUTPUT / "analysis-report.md").write_text(report)

    stats = f"""# Statistical appendix

- Independent runs: one per implementation.
- Seed: 101 for both runs.
- Training rows: 200 per run; these are not independent replicates.
- Samples per update: 100.
- Metric direction: lower energy/site is better; lower time is faster.
- No p-value, confidence interval across runs, or standardized effect size is reported.
- Last-10 SD across rows, chunked: {chunked['trailing_10_sd_across_rows']:.8f}.
- Last-10 SD across rows, full batch: {full['trailing_10_sd_across_rows']:.8f}.
- The two runs use the same model definition, hyperparameters, and seed but draw
  separate stochastic samples; row-wise differences are not treated as paired tests.
"""
    (OUTPUT / "stats-appendix.md").write_text(stats)

    catalog = f"""# Figure catalog

## Figure 01: energy and total training time

- Files: `figures/figure-01-energy-and-total-time.svg|pdf|png|tiff`.
- Purpose: compare all 200 energy observations and total recorded training time.
- Source: `{runs['chunked']['training_sha256']}` (chunked CSV) and
  `{runs['no_chunk']['training_sha256']}` (full-batch CSV).
- Observation: use the curves for optimization behavior and the bars for wall-time
  scale; do not infer seed-level uncertainty.
- Implication: determines whether a multi-seed confirmation is justified.

## Figure 02: per-step timing

- Files: `figures/figure-02-step-time.svg|pdf|png|tiff`.
- Purpose: separate first-trace cost from steady-state update time.
- Observation: the log scale displays both the first compiled step and later steps.
- Caveat: timings are one process run per implementation on the same GPU model.
"""
    (OUTPUT / "figure-catalog.md").write_text(catalog)

    qa = """# Figure QA

- PASS: all 200 rows from each implementation are plotted without exclusion.
- PASS: the energy panel distinguishes raw traces from trailing-10 means.
- PASS: total and per-step timing are shown separately.
- PASS: one-seed and autocorrelation limitations are explicit.
- PASS: SVG/PDF editable text and PNG/TIFF raster exports are requested.
"""
    (OUTPUT / "FIGURE_QA.md").write_text(qa)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-chunk-run", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, default=REFERENCE_RUN)
    return parser.parse_args()


def main():
    args = parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    runs = {
        "chunked": load_run(args.reference_run),
        "no_chunk": load_run(args.no_chunk_run),
    }
    summaries = {name: summarize(name, run) for name, run in runs.items()}
    make_main_figure(runs, summaries)
    make_timing_figure(runs)
    write_reports(runs, summaries)
    print(
        json.dumps(
            {
                "status": "complete",
                "analysis_output": str(OUTPUT),
                "inferential_statistics": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
