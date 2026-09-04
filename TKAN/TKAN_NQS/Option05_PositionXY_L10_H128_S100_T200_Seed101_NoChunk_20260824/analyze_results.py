"""Descriptive comparison of position-conditioned and former option 5."""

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
    / "Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822"
    / "results/option05_no_chunk_seed101_20260822/option_05_wide_sine_no_chunk"
)
POSITION_RUN = (
    PROJECT
    / "results/position_xy_l10_h128_s100_t200_seed101_20260824"
    / "option_05_position_xy"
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
    "former": {
        "label": "Former option 5",
        "color": "#0072B2",
        "linestyle": "--",
    },
    "position_xy": {
        "label": "Option 5 + XY position",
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
        "arm": name,
        "parameter_count": int(run["result"]["parameter_count"]),
        "seed_count": 1,
        "training_rows": 200,
        "first_energy_per_site": float(energy[0]),
        "final_energy_per_site": float(energy[-1]),
        "best_energy_per_site": float(np.min(energy)),
        "mean_energy_per_site_across_steps": float(np.mean(energy)),
        "trailing_10_mean_energy_per_site": float(np.mean(energy[-10:])),
        "trailing_10_sd_across_rows": float(np.std(energy[-10:], ddof=0)),
        "trailing_50_mean_energy_per_site": float(np.mean(energy[-50:])),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "training_seconds": float(run["result"]["training_seconds"]),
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


def make_energy_figure(runs, summaries):
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(7.2047, 3.4), constrained_layout=True)
    for name in ("former", "position_xy"):
        style = STYLES[name]
        rows = runs[name]["rows"]
        steps = np.asarray([row["step"] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        ax.plot(
            steps,
            energy,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=0.75,
            alpha=0.28,
        )
        ax.plot(
            steps[9:],
            rolling(energy),
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.8,
            label=(
                f"{style['label']}  "
                f"(last-10 {summaries[name]['trailing_10_mean_energy_per_site']:.4f})"
            ),
        )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Mean local energy per site")
    ax.set_xlim(1, 200)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    ax.legend(loc="upper right")
    ax.text(
        0.01,
        0.03,
        "Thin: per-update estimate; thick: trailing-10 mean; n = 1 seed per arm",
        transform=ax.transAxes,
        color="#555555",
    )
    save_figure(fig, FIGURES / "figure-01-energy-per-site-vs-step")


def make_timing_figure(runs, summaries):
    configure_matplotlib()
    fig, (total_ax, step_ax) = plt.subplots(
        1,
        2,
        figsize=(7.2047, 3.1),
        constrained_layout=True,
    )
    names = ("former", "position_xy")
    x = np.arange(2)
    minutes = [summaries[name]["training_seconds"] / 60.0 for name in names]
    colors = [STYLES[name]["color"] for name in names]
    bars = total_ax.bar(x, minutes, color=colors, width=0.62)
    total_ax.set_xticks(x, ["Former", "+ XY position"])
    total_ax.set_ylabel("Recorded training time (min)")
    total_ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    for bar, value in zip(bars, minutes):
        total_ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.2f}",
            ha="center",
            va="bottom",
        )
    total_ax.text(0.01, 0.98, "a", transform=total_ax.transAxes, va="top", fontweight="bold", fontsize=9)

    for name in names:
        style = STYLES[name]
        rows = runs[name]["rows"]
        step_ax.plot(
            [row["step"] for row in rows],
            [row["step_seconds"] for row in rows],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.0,
            label=style["label"],
        )
    step_ax.set_yscale("log")
    step_ax.set_xlabel("Training step")
    step_ax.set_ylabel("Step time (s, log scale)")
    step_ax.set_xlim(1, 200)
    step_ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    step_ax.legend(loc="best")
    step_ax.text(0.01, 0.98, "b", transform=step_ax.transAxes, va="top", fontweight="bold", fontsize=9)
    save_figure(fig, FIGURES / "figure-02-training-time")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    runs = {
        "former": load_run(REFERENCE_RUN),
        "position_xy": load_run(POSITION_RUN),
    }
    summaries = {name: summarize(name, run) for name, run in runs.items()}
    summary_rows = [summaries[name] for name in ("former", "position_xy")]
    write_csv(OUTPUT / "comparison-summary.csv", summary_rows)

    combined_rows = []
    for name in ("former", "position_xy"):
        for row in runs[name]["rows"]:
            combined_rows.append({"arm": name, **row})
    write_csv(OUTPUT / "combined-training.csv", combined_rows)

    former = summaries["former"]
    position = summaries["position_xy"]
    comparison = {
        "comparison_unit": "one_seed_level_training_trajectory_per_arm",
        "seed": 101,
        "inferential_statistics_performed": False,
        "reason_no_inference": (
            "The 200 rows are autocorrelated optimizer states and there is one seed per arm."
        ),
        "former": former,
        "position_xy": position,
        "position_minus_former": {
            "parameter_count": position["parameter_count"] - former["parameter_count"],
            "final_energy_per_site": (
                position["final_energy_per_site"] - former["final_energy_per_site"]
            ),
            "best_energy_per_site": (
                position["best_energy_per_site"] - former["best_energy_per_site"]
            ),
            "trailing_10_mean_energy_per_site": (
                position["trailing_10_mean_energy_per_site"]
                - former["trailing_10_mean_energy_per_site"]
            ),
            "trailing_50_mean_energy_per_site": (
                position["trailing_50_mean_energy_per_site"]
                - former["trailing_50_mean_energy_per_site"]
            ),
            "training_seconds": (
                position["training_seconds"] - former["training_seconds"]
            ),
            "training_time_ratio": (
                position["training_seconds"] / former["training_seconds"]
            ),
            "post_trace_median_step_time_ratio": (
                position["post_trace_median_step_seconds"]
                / former["post_trace_median_step_seconds"]
            ),
        },
        "training_sha256": {
            name: runs[name]["training_sha256"] for name in runs
        },
    }
    (OUTPUT / "comparison.json").write_text(json.dumps(comparison, indent=2))

    make_energy_figure(runs, summaries)
    make_timing_figure(runs, summaries)

    delta = comparison["position_minus_former"]
    direction = "lower" if delta["trailing_10_mean_energy_per_site"] < 0 else "higher"
    report = f"""# Position-conditioned option-5 comparison

## Analysis question

Under the locked L10, H128, 100-sample, 200-step, Adam `5e-4`, seed-101,
full-batch protocol, does adding the current site's normalized absolute XY position
change option-5 training energy and runtime?

## Evidence boundary

There is one stochastic trajectory per arm. The 200 training rows are ordered,
autocorrelated optimizer states, not independent replicates. No significance test,
across-seed confidence interval, or general architecture ranking is valid.

## Descriptive results

| Arm | Parameters | Final E/site | Best E/site | Last-10 mean | Last-50 mean | Training time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Former option 5 | {former['parameter_count']:,} | {former['final_energy_per_site']:.8f} | {former['best_energy_per_site']:.8f} | {former['trailing_10_mean_energy_per_site']:.8f} | {former['trailing_50_mean_energy_per_site']:.8f} | {former['training_seconds']:.3f} |
| Option 5 + XY | {position['parameter_count']:,} | {position['final_energy_per_site']:.8f} | {position['best_energy_per_site']:.8f} | {position['trailing_10_mean_energy_per_site']:.8f} | {position['trailing_50_mean_energy_per_site']:.8f} | {position['training_seconds']:.3f} |

Position minus former:

- Final energy/site: `{delta['final_energy_per_site']:+.8f}`.
- Best energy/site: `{delta['best_energy_per_site']:+.8f}`.
- Last-10 mean energy/site: `{delta['trailing_10_mean_energy_per_site']:+.8f}`.
- Last-50 mean energy/site: `{delta['trailing_50_mean_energy_per_site']:+.8f}`.
- Parameters: `{delta['parameter_count']:+d}`.
- Training-time ratio: `{delta['training_time_ratio']:.3f}x`.
- Post-trace median step-time ratio: `{delta['post_trace_median_step_time_ratio']:.3f}x`.

## Interpretation

The position-conditioned arm has a {direction} observed last-10 training energy
than the former arm under seed 101. This is a descriptive finite-budget result.
Adding XY also changes input-kernel fan-in and its initialized weights, so this
comparison does not isolate coordinate information from the associated
initialization/parameterization change.

## Claim candidate

- Claim: Under this one-seed locked protocol, adding normalized current-site XY
  produced the reported numerical change in the observed training trajectory.
- Allowed wording: describe the seed-101 final, best, trailing-window, and timing
  differences exactly.
- Forbidden wording: XY significantly or generally improves/degrades TKAN_NQS.
- Uncertainty: no seed replication and no independent final evaluation.
- Next check: replicate the locked two-arm comparison across predeclared seeds.
- Decision: keep as a provisional screening result.
"""
    (OUTPUT / "analysis-report.md").write_text(report)

    stats = f"""# Statistical appendix

- Primary metric: energy per site; lower is better.
- Experimental unit: independently initialized seed-level run.
- Seed-level sample size: `n=1` per arm.
- Training rows: 200 per arm; retained in full with no exclusions.
- Inferential tests: none. Training steps are not treated as independent samples.
- Across-seed uncertainty: unavailable.
- Descriptive effect: position-minus-former last-10 mean energy/site
  `{delta['trailing_10_mean_energy_per_site']:+.8f}`.
- Within-trajectory last-10 SDs: former
  `{former['trailing_10_sd_across_rows']:.8f}`, position
  `{position['trailing_10_sd_across_rows']:.8f}`. These are trajectory
  fluctuations, not standard errors of model performance.
- Multiple-comparison correction: not applicable; one predeclared contrast.
"""
    (OUTPUT / "stats-appendix.md").write_text(stats)

    catalog = """# Figure catalog

## Figure 1: Energy per site versus training step

- File stem: `figures/figure-01-energy-per-site-vs-step`.
- Purpose: determine whether position conditioning changes the optimization trajectory.
- Data: all 200 rows from each arm; thin raw estimates and thick trailing-10 means.
- Observation: compare the late-window level and the route taken to reach it.
- Interpretation boundary: no uncertainty band is shown because there is one seed.

## Figure 2: Training time

- File stem: `figures/figure-02-training-time`.
- Purpose: quantify runtime cost of the two additional deterministic input channels.
- Data: recorded total time and every per-update time from both runs.
- Observation: compare total time and post-trace step-time scale.
- Interpretation boundary: timing comes from separate executions and may reflect host load.
"""
    (OUTPUT / "figure-catalog.md").write_text(catalog)

    contract = f"""# Figure contract

- Core conclusion: under seed 101, position conditioning yields a {direction}
  observed trailing-10 energy by `{abs(delta['trailing_10_mean_energy_per_site']):.8f}/site`.
- Archetype: quantitative grid.
- Backend: Python only.
- Hero evidence: complete energy trajectories.
- Supporting evidence: total and per-step timing.
- Statistics: descriptive only, `n=1` seed per arm.
- Source data: 400 rows total; no exclusions.
- Reviewer risk: changed fan-in/initialization and absent seed replication.
"""
    (OUTPUT / "FIGURE_CONTRACT.md").write_text(contract)

    figure_files = sorted(FIGURES.iterdir())
    assert len(figure_files) == 8
    assert all(path.stat().st_size > 0 for path in figure_files)
    qa = f"""# Figure QA

- Backend: Python/matplotlib exclusively.
- Source rows: 200 former + 200 position-conditioned = 400; no exclusions.
- Main smoothing: trailing-10 arithmetic mean over contiguous rows; raw rows retained.
- Uncertainty: no bands or inferential markers because `n=1` seed per arm.
- Colors: Okabe-Ito blue/orange plus distinct dashed/solid line styles.
- Exports: SVG and PDF vector; PNG 300 dpi; TIFF 600 dpi with LZW compression.
- Export count: {len(figure_files)} nonempty files.
- Editable text: SVG text preserved; PDF TrueType embedding requested.
- Main caveat: separate-run timing and changed input fan-in.
"""
    (OUTPUT / "FIGURE_QA.md").write_text(qa)

    summary = f"""# Completed position-conditioned option-5 experiment

The isolated L10/H128/100-sample/200-step/seed-101 full-batch run completed
without a final evaluation. The position-conditioned last-10 energy/site is
`{position['trailing_10_mean_energy_per_site']:.8f}` versus
`{former['trailing_10_mean_energy_per_site']:.8f}` for former option 5, a
position-minus-former difference of
`{delta['trailing_10_mean_energy_per_site']:+.8f}/site`.

This is a one-seed descriptive screening result, not a significance claim.
"""
    (PROJECT / "summary.md").write_text(summary)

    print(
        "ANALYSIS_DONE "
        f"delta_tail10={delta['trailing_10_mean_energy_per_site']:+.8f} "
        f"time_ratio={delta['training_time_ratio']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
