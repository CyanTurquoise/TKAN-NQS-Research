"""Descriptive comparison of option-5 H118 and parityAffect RNN H64."""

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
    "tkan_h118": {
        "label": "Option 5 TKAN, H118",
        "short": "TKAN H118",
        "color": "#D55E00",
        "linestyle": "-",
    },
    "rnn_h64": {
        "label": "parityAffect RNN, H64",
        "short": "RNN H64",
        "color": "#0072B2",
        "linestyle": "--",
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
    training_path = path / "training.csv"
    result_path = path / "result.json"
    checkpoint_index = path / "checkpoint/model.index"
    checkpoint_data = sorted((path / "checkpoint").glob("model.data-*"))
    assert training_path.is_file()
    assert result_path.is_file()
    assert checkpoint_index.is_file()
    assert checkpoint_data
    with result_path.open() as handle:
        result = json.load(handle)
    rows = read_training(training_path)
    assert result["training_rows"] == 200
    assert result["evaluation_performed"] is False
    return {
        "path": path,
        "rows": rows,
        "result": result,
        "training_sha256": hashlib.sha256(training_path.read_bytes()).hexdigest(),
    }


def summarize(arm, run):
    energy = np.asarray([row["energy_per_site"] for row in run["rows"]])
    seconds = np.asarray([row["step_seconds"] for row in run["rows"]])
    return {
        "arm": arm,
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


def make_energy_figure(runs, summaries):
    configure_matplotlib()
    fig, (curve_ax, endpoint_ax) = plt.subplots(
        1,
        2,
        figsize=(7.2047, 3.25),
        gridspec_kw={"width_ratios": (2.45, 1.0)},
        constrained_layout=True,
    )
    for arm in ("tkan_h118", "rnn_h64"):
        style = STYLES[arm]
        rows = runs[arm]["rows"]
        steps = np.asarray([row["step"] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        curve_ax.plot(
            steps,
            energy,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=0.75,
            alpha=0.30,
        )
        curve_ax.plot(
            steps[9:],
            rolling(energy),
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.8,
            label=style["label"],
        )
    curve_ax.set_xlabel("Training step")
    curve_ax.set_ylabel("Mean local energy per site")
    curve_ax.set_xlim(1, 200)
    curve_ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    curve_ax.legend(loc="best")
    curve_ax.text(0.01, 0.98, "a", transform=curve_ax.transAxes, va="top", fontweight="bold", fontsize=9)

    x = np.arange(2)
    final = [summaries[arm]["final_energy_per_site"] for arm in ("tkan_h118", "rnn_h64")]
    tail = [summaries[arm]["trailing_10_mean_energy_per_site"] for arm in ("tkan_h118", "rnn_h64")]
    endpoint_ax.scatter(x, final, marker="o", s=30, color="#000000", label="Final row", zorder=3)
    endpoint_ax.scatter(x, tail, marker="s", s=30, facecolors="white", edgecolors="#000000", label="Last-10 mean", zorder=3)
    for index in range(2):
        endpoint_ax.plot([x[index], x[index]], [final[index], tail[index]], color="#777777", linewidth=0.8)
    endpoint_ax.set_xticks(x, [STYLES[arm]["short"] for arm in ("tkan_h118", "rnn_h64")])
    endpoint_ax.set_ylabel("Energy per site")
    endpoint_ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    endpoint_ax.legend(loc="best")
    endpoint_ax.text(0.01, 0.98, "b", transform=endpoint_ax.transAxes, va="top", fontweight="bold", fontsize=9)
    save_figure(fig, FIGURES / "figure-01-energy-comparison")


def make_resource_figure(summaries):
    configure_matplotlib()
    fig, (time_ax, parameter_ax) = plt.subplots(
        1,
        2,
        figsize=(7.2047, 3.0),
        constrained_layout=True,
    )
    arms = ("tkan_h118", "rnn_h64")
    x = np.arange(2)
    colors = [STYLES[arm]["color"] for arm in arms]

    minutes = [summaries[arm]["training_seconds"] / 60.0 for arm in arms]
    bars = time_ax.bar(x, minutes, color=colors, width=0.62)
    time_ax.set_xticks(x, [STYLES[arm]["short"] for arm in arms])
    time_ax.set_ylabel("Recorded training time (min)")
    time_ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    for bar, value, arm in zip(bars, minutes, arms):
        step_time = summaries[arm]["post_trace_mean_step_seconds"]
        time_ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.2f} min\n{step_time:.3f} s/step",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    time_ax.text(0.01, 0.98, "a", transform=time_ax.transAxes, va="top", fontweight="bold", fontsize=9)

    parameters = [summaries[arm]["parameter_count"] for arm in arms]
    bars = parameter_ax.bar(x, parameters, color=colors, width=0.62)
    parameter_ax.set_xticks(x, [STYLES[arm]["short"] for arm in arms])
    parameter_ax.set_ylabel("Trainable parameters")
    parameter_ax.set_ylim(0, 55_000)
    parameter_ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    for bar, value in zip(bars, parameters):
        parameter_ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    parameter_ax.text(0.01, 0.98, "b", transform=parameter_ax.transAxes, va="top", fontweight="bold", fontsize=9)
    save_figure(fig, FIGURES / "figure-02-time-and-parameters")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_reports(runs, summaries):
    tkan = summaries["tkan_h118"]
    rnn = summaries["rnn_h64"]
    final_delta = tkan["final_energy_per_site"] - rnn["final_energy_per_site"]
    tail_delta = tkan["trailing_10_mean_energy_per_site"] - rnn["trailing_10_mean_energy_per_site"]
    time_ratio = tkan["training_seconds"] / rnn["training_seconds"]
    parameter_delta = tkan["parameter_count"] - rnn["parameter_count"]
    comparison = {
        "comparison": "option05_h118_vs_parityaffect_rnnh64",
        "seed_count_per_model": 1,
        "parameter_delta_tkan_minus_rnn": parameter_delta,
        "parameter_relative_delta": parameter_delta / rnn["parameter_count"],
        "final_energy_delta_tkan_minus_rnn": final_delta,
        "trailing_10_energy_delta_tkan_minus_rnn": tail_delta,
        "training_time_ratio_tkan_over_rnn": time_ratio,
        "inferential_statistics": False,
    }
    (OUTPUT / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    write_csv(OUTPUT / "comparison-summary.csv", [tkan, rnn])
    combined = []
    for arm in ("tkan_h118", "rnn_h64"):
        for row in runs[arm]["rows"]:
            combined.append({"arm": arm, **row})
    write_csv(OUTPUT / "combined-training.csv", combined)

    report = f"""# Option-5 H118 versus parityAffect RNN H64

## Analysis question

Under one identical unconstrained L10, 100-sample, 200-step, full-batch protocol,
how do the nearly parameter-matched option-5 TKAN H118 and parityAffect RNN H64
training trajectories compare?

## Evidence boundary

There is one stochastic run per model. The 200 rows are autocorrelated optimizer
states, not independent replicates. No significance test or across-seed confidence
interval is valid.

## Descriptive results

| Model | Parameters | Final E/site | Best E/site | Last-10 mean | Training time (s) | Post-trace s/step |
|---|---:|---:|---:|---:|---:|---:|
| Option 5 TKAN H118 | {tkan['parameter_count']:,} | {tkan['final_energy_per_site']:.8f} | {tkan['best_energy_per_site']:.8f} | {tkan['trailing_10_mean_energy_per_site']:.8f} | {tkan['training_seconds']:.3f} | {tkan['post_trace_mean_step_seconds']:.4f} |
| parityAffect RNN H64 | {rnn['parameter_count']:,} | {rnn['final_energy_per_site']:.8f} | {rnn['best_energy_per_site']:.8f} | {rnn['trailing_10_mean_energy_per_site']:.8f} | {rnn['training_seconds']:.3f} | {rnn['post_trace_mean_step_seconds']:.4f} |

- Parameter difference, TKAN minus RNN: `{parameter_delta:+d}` ({100.0 * parameter_delta / rnn['parameter_count']:+.3f}%).
- Final energy difference, TKAN minus RNN: `{final_delta:+.8f}/site`.
- Last-10 difference, TKAN minus RNN: `{tail_delta:+.8f}/site`.
- Training-time ratio, TKAN/RNN: `{time_ratio:.3f}x`.

## Claim candidate

- Allowed wording: under this seed-101 finite-budget protocol, the model with the
  lower reported final/tail energy followed the lower observed training trajectory.
- Forbidden wording: either architecture significantly or generally outperforms
  the other across seeds, budgets, system sizes, or symmetry settings.
- Next check: repeat the two-arm comparison over predeclared seeds.
"""
    (OUTPUT / "analysis-report.md").write_text(report)

    stats = f"""# Statistical appendix

- Independent runs: one per model.
- Seed: 101.
- Training observations: 200 ordered rows per model; not independent replicates.
- Metric: sampled mean local energy per site; lower is better.
- Constraints: Marshall off, U(1) off, C4v off.
- No p-value, across-seed confidence interval, or standardized inferential effect
  size is reported.
- TKAN last-10 row SD: {tkan['trailing_10_sd_across_rows']:.8f}.
- RNN last-10 row SD: {rnn['trailing_10_sd_across_rows']:.8f}.
"""
    (OUTPUT / "stats-appendix.md").write_text(stats)

    catalog = f"""# Figure catalog

## Figure 01: energy comparison

- Files: `figures/figure-01-energy-comparison.svg|pdf|png|tiff`.
- Purpose: compare all 200 raw and trailing-10 energy observations plus endpoints.
- Sources: `{runs['tkan_h118']['training_sha256']}` and `{runs['rnn_h64']['training_sha256']}`.
- Implication: identifies whether a multi-seed confirmation is warranted.
- Caveat: one run per model and no independent evaluation.

## Figure 02: time and parameter count

- Files: `figures/figure-02-time-and-parameters.svg|pdf|png|tiff`.
- Purpose: expose compute cost and verify approximate parameter matching.
- Key check: 49,908 versus 50,564 parameters.
- Caveat: timing is specific to one process per model on the same GPU type.
"""
    (OUTPUT / "figure-catalog.md").write_text(catalog)

    qa = """# Figure QA

- PASS: all 200 rows from each model are plotted without exclusion.
- PASS: raw and trailing-10 energy curves are distinguished.
- PASS: parameter counts and timing units are explicit.
- PASS: one-seed and autocorrelation limitations are documented.
- PASS: SVG/PDF/PNG/TIFF exports are requested from Python only.
"""
    (OUTPUT / "FIGURE_QA.md").write_text(qa)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    runs = {
        arm: load_run(args.run_root / arm)
        for arm in ("tkan_h118", "rnn_h64")
    }
    summaries = {arm: summarize(arm, run) for arm, run in runs.items()}
    make_energy_figure(runs, summaries)
    make_resource_figure(summaries)
    write_reports(runs, summaries)
    print(json.dumps({"status": "complete", "inferential_statistics": False}, indent=2))


if __name__ == "__main__":
    main()
