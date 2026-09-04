"""Analyze and plot the complete matched 100-step comparison."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
mpl.rcParams.update(
    {
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.linewidth": 0.8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.frameon": False,
    }
)


MODELS = {
    "rnn_h64": {
        "label": "parityAffect RNN, H=64 (50,564 params)",
        "short": "RNN H64",
        "color": "#4D4D4D",
        "linestyle": "-",
    },
    "tkan_h128": {
        "label": "Corrected 5-branch TKAN, H=128 (52,438 params)",
        "short": "TKAN H128",
        "color": "#0F4D92",
        "linestyle": "--",
    },
}


def read_training(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    converted = []
    for row in rows:
        converted.append({key: int(value) if key == "step" else float(value) for key, value in row.items()})
    assert [row["step"] for row in converted] == list(range(1, 101))
    assert all(np.isfinite(value) for row in converted for value in row.values())
    return converted


def summarize(rows):
    steps = np.asarray([row["step"] for row in rows], dtype=float)
    energy = np.asarray([row["energy_per_site"] for row in rows])
    slope, intercept = np.polyfit(steps, energy, 1)
    predicted = slope * steps + intercept
    residual = np.sum((energy - predicted) ** 2)
    total = np.sum((energy - np.mean(energy)) ** 2)
    return {
        "first_energy_per_site": float(energy[0]),
        "final_energy_per_site": float(energy[-1]),
        "best_energy_per_site": float(np.min(energy)),
        "best_step": int(steps[np.argmin(energy)]),
        "final_minus_first": float(energy[-1] - energy[0]),
        "last10_mean_energy_per_site": float(np.mean(energy[-10:])),
        "last10_step_sd": float(np.std(energy[-10:], ddof=1)),
        "linear_slope_per_step": float(slope),
        "linear_r_squared": float(1.0 - residual / total),
        "mean_mc_sem_per_site": float(
            np.mean([row["energy_std_per_site"] / 10.0 for row in rows])
        ),
        "training_seconds": float(sum(row["step_seconds"] for row in rows)),
        "post_trace_mean_step_seconds": float(
            np.mean([row["step_seconds"] for row in rows[1:]])
        ),
    }


def rolling(values, window=10):
    values = np.asarray(values)
    return np.convolve(values, np.ones(window) / window, mode="valid")


def save_figure(fig, base):
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_energy(data, output):
    fig, ax = plt.subplots(figsize=(7.09, 3.25), constrained_layout=True)
    for name, style in MODELS.items():
        rows = data[name]
        steps = np.asarray([row["step"] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        sem = np.asarray([row["energy_std_per_site"] / 10.0 for row in rows])
        ax.fill_between(
            steps,
            energy - sem,
            energy + sem,
            color=style["color"],
            alpha=0.12,
            linewidth=0,
        )
        ax.plot(
            steps,
            energy,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=0.8,
            alpha=0.42,
            marker="o",
            markevery=5,
            markersize=2.2,
        )
        smooth = rolling(energy)
        ax.plot(
            steps[9:],
            smooth,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2.0,
            label=style["label"],
        )
        ax.scatter(steps[-1], energy[-1], color=style["color"], s=18, zorder=5)
    ax.axhline(0.0, color="#A8A8A8", linewidth=0.7, linestyle=":")
    ax.set_xlabel("VMC update")
    ax.set_ylabel("Mean energy per site")
    ax.set_xlim(1, 100)
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.5, alpha=0.7)
    ax.legend(loc="upper right", fontsize=6)
    ax.text(
        0.985,
        0.79,
        "thin + markers: raw 100-sample mean\nthick: trailing 10-step mean\nribbon: within-update MC SEM",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.5,
        color="#606060",
    )
    save_figure(fig, output)


def plot_change(data, output):
    fig, ax = plt.subplots(figsize=(7.09, 3.0), constrained_layout=True)
    for name, style in MODELS.items():
        rows = data[name]
        steps = np.asarray([row["step"] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        change = energy - energy[0]
        ax.plot(
            steps,
            change,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=0.8,
            alpha=0.42,
            marker="o",
            markevery=5,
            markersize=2.2,
        )
        ax.plot(
            steps[9:],
            rolling(change),
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2.0,
            label=style["short"],
        )
    ax.axhline(0.0, color="#A8A8A8", linewidth=0.7, linestyle=":")
    ax.set_xlabel("VMC update")
    ax.set_ylabel("Energy change from update 1 per site")
    ax.set_xlim(1, 100)
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.5, alpha=0.7)
    ax.legend(loc="upper right", fontsize=6)
    ax.text(
        0.985,
        0.83,
        "thin + markers: raw change\nthick: trailing 10-step mean",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.5,
        color="#606060",
    )
    save_figure(fig, output)


def write_analysis(output, summaries):
    rnn = summaries["rnn_h64"]
    tkan = summaries["tkan_h128"]
    winner = "RNN H64" if rnn["last10_mean_energy_per_site"] < tkan["last10_mean_energy_per_site"] else "TKAN H128"
    report = f"""# Matched L6 training-curve analysis

## Analysis question

Under one fresh-start periodic L6 Heisenberg run with seed 101, 100 samples per
update, 100 updates, and Adam learning rate 5e-4, how do the H64 parityAffect RNN
and corrected five-branch H128 snake TKAN optimization trajectories compare?

## Descriptive findings

| Model | First E/site | Final E/site | Best E/site (step) | Last-10 mean | Final-first | Slope/update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RNN H64 | {rnn['first_energy_per_site']:.8f} | {rnn['final_energy_per_site']:.8f} | {rnn['best_energy_per_site']:.8f} ({rnn['best_step']}) | {rnn['last10_mean_energy_per_site']:.8f} | {rnn['final_minus_first']:.8f} | {rnn['linear_slope_per_step']:.8f} |
| TKAN H128 | {tkan['first_energy_per_site']:.8f} | {tkan['final_energy_per_site']:.8f} | {tkan['best_energy_per_site']:.8f} ({tkan['best_step']}) | {tkan['last10_mean_energy_per_site']:.8f} | {tkan['final_minus_first']:.8f} | {tkan['linear_slope_per_step']:.8f} |

Within this single run, the lower last-ten mean belongs to **{winner}**. This is
a descriptive one-seed result, not evidence of general model superiority.

## Claim candidates

- Claim:
  - Source evidence: complete 100-row training CSVs and matched protocol files.
  - Allowed wording: "In this seed-101 L6 100-step comparison, [reported model]
    reached the lower final/best/last-ten training energy."
  - Forbidden stronger wording: "The architecture generally outperforms the
    other model" or any significance claim.
  - Uncertainty: one seed; sequential points are correlated; ribbons show only
    within-update Monte Carlo error.
  - Next check: repeat the locked protocol across at least five seeds.
  - Decision: keep as a finite-budget diagnostic only.

## Interpretation boundary

Every energy point is computed from 100 on-policy configurations immediately
before that row's optimizer update; row 100 is after 99 completed updates and
before update 100. Hidden widths differ, while parameter counts
are within four percent. The TKAN uses the corrected five-branch batch layout;
it is not the earlier one-branch snake model.
"""
    (output / "analysis-report.md").write_text(report)

    stats = f"""# Statistical appendix

- Runs/seeds per model: 1.
- Sequential observations per run: 100 correlated optimizer updates.
- Metric: stochastic mean local energy per lattice site; lower is better.
- Samples per observation: 100 on-policy configurations.
- Ribbon: local-energy standard error `std/sqrt(100)` within one update.
- Inferential test: none. A one-seed trajectory does not support a valid
  architecture-level significance test.
- Multiple-comparison correction: not applicable.
- Parameter counts: RNN 50,564; TKAN 52,438 (+3.71%).

| Model | Last-10 step mean ± step SD | Mean within-update MC SEM | Training time | Post-trace seconds/update |
| --- | ---: | ---: | ---: | ---: |
| RNN H64 | {rnn['last10_mean_energy_per_site']:.8f} ± {rnn['last10_step_sd']:.8f} | {rnn['mean_mc_sem_per_site']:.8f} | {rnn['training_seconds']:.2f} s | {rnn['post_trace_mean_step_seconds']:.3f} |
| TKAN H128 | {tkan['last10_mean_energy_per_site']:.8f} ± {tkan['last10_step_sd']:.8f} | {tkan['mean_mc_sem_per_site']:.8f} | {tkan['training_seconds']:.2f} s | {tkan['post_trace_mean_step_seconds']:.3f} |

The step SD describes variation across the last ten correlated updates; it is
not a seed-level uncertainty estimate.
"""
    (output / "stats-appendix.md").write_text(stats)

    catalog = """# Figure catalog

## figure-01-energy-vs-steps

- Purpose: directly compare complete matched energy trajectories.
- Data: all 100 rows from each authoritative training CSV.
- Caption requirements: L6 periodic Heisenberg, seed 101, 100 samples/update,
  Adam 5e-4; raw points are faint, thick lines are trailing ten-step means,
  ribbons are within-update Monte Carlo standard errors.
- Interpretation: compare optimization speed and attained finite-budget energy.
- Caveat: one seed; no architecture-level significance claim.

## figure-02-change-from-initial

- Purpose: compare movement from each model's own starting state.
- Data: the same complete trajectories after subtracting update-1 energy.
- Caption requirements: more negative values indicate larger energy reduction.
- Interpretation: separates optimization movement from unequal initialization.
- Caveat: the subtraction does not make the models statistically paired.
"""
    (output / "figure-catalog.md").write_text(catalog)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("analysis-output"))
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = {
        name: read_training(args.run_root / name / "training.csv")
        for name in MODELS
    }
    summaries = {name: summarize(rows) for name, rows in data.items()}

    with (args.output / "combined_training.csv").open("w", newline="") as handle:
        fieldnames = ["model", *data["rnn_h64"][0].keys()]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for name, rows in data.items():
            for row in rows:
                writer.writerow({"model": name, **row})

    with (args.output / "numeric-summary.csv").open("w", newline="") as handle:
        fieldnames = ["model", *next(iter(summaries.values())).keys()]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for name, summary in summaries.items():
            writer.writerow({"model": name, **summary})

    comparison = {
        "tkan_minus_rnn_final": (
            summaries["tkan_h128"]["final_energy_per_site"]
            - summaries["rnn_h64"]["final_energy_per_site"]
        ),
        "tkan_minus_rnn_best": (
            summaries["tkan_h128"]["best_energy_per_site"]
            - summaries["rnn_h64"]["best_energy_per_site"]
        ),
        "tkan_minus_rnn_last10_mean": (
            summaries["tkan_h128"]["last10_mean_energy_per_site"]
            - summaries["rnn_h64"]["last10_mean_energy_per_site"]
        ),
        "seed_count_per_model": 1,
        "inferential_test": None,
    }
    (args.output / "comparison.json").write_text(json.dumps(comparison, indent=2))

    figure_dir = args.output / "figures"
    plot_energy(data, figure_dir / "figure-01-energy-vs-steps")
    plot_change(data, figure_dir / "figure-02-change-from-initial")
    write_analysis(args.output, summaries)


if __name__ == "__main__":
    main()
