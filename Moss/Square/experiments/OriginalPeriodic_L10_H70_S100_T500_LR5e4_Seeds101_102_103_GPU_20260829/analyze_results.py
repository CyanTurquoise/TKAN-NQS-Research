"""Validate three completed Moss H=70 runs and create aggregate artifacts."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from protocol import HIDDEN_UNITS, PARAMETER_COUNT, SEEDS, STEPS


FIELDS = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "temperature",
    "learning_rate",
    "step_seconds",
    "cumulative_training_seconds",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def duration(seconds):
    hours, remainder = divmod(seconds, 3600.0)
    minutes, seconds = divmod(remainder, 60.0)
    if hours >= 1:
        return f"{int(hours)} h {int(minutes)} min {seconds:.1f} s"
    return f"{int(minutes)} min {seconds:.1f} s"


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
    return rows


def load_run(run_root, seed):
    run_dir = run_root / f"seed_{seed}"
    protocol = json.loads((run_dir / "protocol.json").read_text())
    result = json.loads((run_dir / "result.json").read_text())
    rows = read_rows(run_dir / "training.csv")
    if protocol["seed"] != seed or result["seed"] != seed:
        raise RuntimeError(f"seed metadata mismatch in {run_dir}")
    if protocol["planned_seeds"] != list(SEEDS):
        raise RuntimeError(f"planned seed set mismatch in {run_dir}")
    if protocol["hidden_units"] != HIDDEN_UNITS:
        raise RuntimeError(f"hidden width mismatch in {run_dir}")
    if result["parameter_count"] != PARAMETER_COUNT:
        raise RuntimeError(f"parameter count mismatch in {run_dir}")
    expected_flags = {
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
    }
    observed_flags = {key: protocol[key] for key in expected_flags}
    if observed_flags != expected_flags:
        raise RuntimeError(f"physics flag mismatch in {run_dir}: {observed_flags}")
    if len(rows) != STEPS:
        raise RuntimeError(f"expected {STEPS} rows in {run_dir}, found {len(rows)}")
    steps = np.asarray([row["step"] for row in rows], dtype=np.int64)
    if not np.array_equal(steps, np.arange(1, STEPS + 1)):
        raise RuntimeError(f"incomplete step sequence in {run_dir}")
    values = np.asarray([[row[field] for field in FIELDS[1:]] for row in rows])
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"non-finite output in {run_dir}")
    if not math.isclose(
        float(np.sum(values[:, 6])),
        float(result["recorded_step_seconds"]),
        abs_tol=1e-6,
    ):
        raise RuntimeError(f"timing mismatch in {run_dir}")
    return {
        "seed": seed,
        "run_dir": run_dir,
        "protocol": protocol,
        "result": result,
        "rows": rows,
        "steps": steps,
        "energy": values[:, 0],
        "energy_std": values[:, 1],
        "imaginary_energy": values[:, 2],
        "step_seconds": values[:, 6],
    }


def configure_plotting():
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


def per_seed_summary(run):
    energy = run["energy"]
    seconds = run["step_seconds"]
    best_index = int(np.argmin(energy))
    result = run["result"]
    return {
        "seed": run["seed"],
        "first_energy_per_site": float(energy[0]),
        "final_energy_per_site": float(energy[-1]),
        "best_energy_per_site": float(energy[best_index]),
        "best_energy_step": best_index + 1,
        "last_10_mean_energy_per_site": float(np.mean(energy[-10:])),
        "last_50_mean_energy_per_site": float(np.mean(energy[-50:])),
        "last_50_sd_across_steps": float(np.std(energy[-50:], ddof=0)),
        "max_abs_imaginary_energy_per_site": float(
            np.max(np.abs(run["imaginary_energy"]))
        ),
        "recorded_step_seconds": float(result["recorded_step_seconds"]),
        "train_call_wall_seconds": float(result["train_call_wall_seconds"]),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
    }


def main():
    args = parse_args()
    runs = [load_run(args.run_root, seed) for seed in SEEDS]
    launcher = json.loads((args.run_root / "launcher_timing.json").read_text())
    if launcher["seeds"] != list(SEEDS):
        raise RuntimeError("launcher seed set does not match the locked protocol")
    output = args.run_root / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=False)
    configure_plotting()
    steps = runs[0]["steps"]
    energies = np.stack([run["energy"] for run in runs])
    energy_mean = np.mean(energies, axis=0)
    energy_sd = np.std(energies, axis=0, ddof=1)
    energy_sem = energy_sd / math.sqrt(len(SEEDS))
    timings = np.stack([run["step_seconds"] for run in runs])
    timing_mean = np.mean(timings, axis=0)
    timing_sd = np.std(timings, axis=0, ddof=1)
    colors = ("#0072B2", "#D55E00", "#009E73")
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    for run, color in zip(runs, colors):
        ax.plot(
            steps,
            run["energy"],
            color=color,
            linewidth=0.8,
            alpha=0.55,
            label=f"Seed {run['seed']}",
        )
    ax.fill_between(
        steps,
        energy_mean - energy_sd,
        energy_mean + energy_sd,
        color="black",
        alpha=0.12,
        linewidth=0,
        label="Across-seed mean ± 1 SD",
    )
    ax.plot(steps, energy_mean, color="black", linewidth=2.0, label="Three-seed mean")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Energy per site, E/N")
    ax.set_xlim(1, STEPS)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", ncol=2)
    save_figure(fig, figures / "energy-per-site-vs-training-step-three-seeds")
    fig, ax = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
    for run, color in zip(runs, colors):
        ax.plot(
            steps,
            run["step_seconds"],
            color=color,
            linewidth=0.8,
            alpha=0.65,
            label=f"Seed {run['seed']}",
        )
    ax.plot(steps, timing_mean, color="black", linewidth=1.8, label="Three-seed mean")
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Step time (seconds, log scale)")
    ax.set_xlim(1, STEPS)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", ncol=2)
    save_figure(fig, figures / "step-time-vs-training-step-three-seeds")
    aggregate_fields = ["step"]
    aggregate_fields += [f"energy_seed_{seed}" for seed in SEEDS]
    aggregate_fields += [
        "energy_mean",
        "energy_sd",
        "energy_sem",
    ]
    aggregate_fields += [f"step_seconds_seed_{seed}" for seed in SEEDS]
    aggregate_fields += ["step_seconds_mean", "step_seconds_sd"]
    with (output / "aggregate_training.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=aggregate_fields)
        writer.writeheader()
        for index, step in enumerate(steps):
            row = {"step": int(step)}
            for run in runs:
                row[f"energy_seed_{run['seed']}"] = float(run["energy"][index])
                row[f"step_seconds_seed_{run['seed']}"] = float(
                    run["step_seconds"][index]
                )
            row.update(
                {
                    "energy_mean": float(energy_mean[index]),
                    "energy_sd": float(energy_sd[index]),
                    "energy_sem": float(energy_sem[index]),
                    "step_seconds_mean": float(timing_mean[index]),
                    "step_seconds_sd": float(timing_sd[index]),
                }
            )
            writer.writerow(row)
    seed_summaries = [per_seed_summary(run) for run in runs]
    with (output / "per-seed-summary.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=seed_summaries[0].keys())
        writer.writeheader()
        writer.writerows(seed_summaries)
    finals = np.asarray([item["final_energy_per_site"] for item in seed_summaries])
    last_10 = np.asarray(
        [item["last_10_mean_energy_per_site"] for item in seed_summaries]
    )
    last_50 = np.asarray(
        [item["last_50_mean_energy_per_site"] for item in seed_summaries]
    )
    train_calls = np.asarray(
        [item["train_call_wall_seconds"] for item in seed_summaries]
    )
    recorded_steps = np.asarray(
        [item["recorded_step_seconds"] for item in seed_summaries]
    )
    aggregate = {
        "experiment": runs[0]["protocol"]["experiment"],
        "seeds": list(SEEDS),
        "seed_count": len(SEEDS),
        "hidden_units": HIDDEN_UNITS,
        "parameter_count": PARAMETER_COUNT,
        "training_rows_per_seed": STEPS,
        "total_training_rows": len(SEEDS) * STEPS,
        "final_energy_per_site_mean": float(np.mean(finals)),
        "final_energy_per_site_sd": float(np.std(finals, ddof=1)),
        "last_10_mean_energy_per_site_across_seeds": float(np.mean(last_10)),
        "last_10_energy_per_site_sd_across_seeds": float(np.std(last_10, ddof=1)),
        "last_50_mean_energy_per_site_across_seeds": float(np.mean(last_50)),
        "last_50_energy_per_site_sd_across_seeds": float(np.std(last_50, ddof=1)),
        "best_three_seed_mean_curve_energy_per_site": float(np.min(energy_mean)),
        "best_three_seed_mean_curve_step": int(np.argmin(energy_mean) + 1),
        "recorded_step_seconds_sum": float(np.sum(recorded_steps)),
        "recorded_step_seconds_mean_per_seed": float(np.mean(recorded_steps)),
        "train_call_wall_seconds_sum": float(np.sum(train_calls)),
        "train_call_wall_seconds_mean_per_seed": float(np.mean(train_calls)),
        "launcher_total_wall_seconds": float(launcher["total_wall_seconds"]),
        "launcher_total_wall_duration": duration(float(launcher["total_wall_seconds"])),
        "post_trace_step_seconds_mean_all_seeds": float(
            np.mean(timings[:, 1:])
        ),
        "post_trace_step_seconds_median_all_seeds": float(
            np.median(timings[:, 1:])
        ),
        "gpu": runs[0]["protocol"]["gpu_details"]["device_name"],
        "cuda_visible_devices": runs[0]["protocol"]["cuda_visible_devices"],
        "tensorflow_version": runs[0]["protocol"]["tensorflow_version"],
        "per_seed": seed_summaries,
    }
    (output / "aggregate-summary.json").write_text(
        json.dumps(aggregate, indent=2) + "\n"
    )
    table_rows = "\n".join(
        "| {seed} | {final_energy_per_site:.10f} | {best_energy_per_site:.10f} "
        "({best_energy_step}) | {last_10_mean_energy_per_site:.10f} | "
        "{recorded_step_seconds:.3f} | {train_call_wall_seconds:.3f} |".format(**item)
        for item in seed_summaries
    )
    (output / "report.md").write_text(
        f"""# Original Moss periodic H=70 three-seed diagnostic

The byte-identical original `Moss/Square` periodic MDPeriodic model was run at
`H=70` with a complex phase head and {PARAMETER_COUNT:,} trainable parameters.
Each seed used 100 samples for 500 Adam updates at constant learning rate 5e-4.
Marshall sign, U(1), C4v, and spin parity were all disabled.

| Seed | Final E/N | Best E/N (step) | Last-10 mean E/N | Recorded steps (s) | Full train call (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
{table_rows}

## Across-seed summary

| Metric | Value |
| --- | ---: |
| Final E/N, mean ± seed SD | {aggregate['final_energy_per_site_mean']:.10f} ± {aggregate['final_energy_per_site_sd']:.10f} |
| Last-10 E/N, mean ± seed SD | {aggregate['last_10_mean_energy_per_site_across_seeds']:.10f} ± {aggregate['last_10_energy_per_site_sd_across_seeds']:.10f} |
| Last-50 E/N, mean ± seed SD | {aggregate['last_50_mean_energy_per_site_across_seeds']:.10f} ± {aggregate['last_50_energy_per_site_sd_across_seeds']:.10f} |
| Sum of recorded optimizer-step time | {aggregate['recorded_step_seconds_sum']:.3f} s |
| Sum of full train-call time | {aggregate['train_call_wall_seconds_sum']:.3f} s |
| Actual sequential launcher wall time | {aggregate['launcher_total_wall_seconds']:.3f} s ({aggregate['launcher_total_wall_duration']}) |
| Median post-trace step time | {aggregate['post_trace_step_seconds_median_all_seeds']:.6f} s |
| GPU | {aggregate['gpu']} |

These are finite-budget training trajectories. The three seeds permit a
descriptive across-seed SD, but no independent post-checkpoint evaluation or
formal inferential comparison was performed.
"""
    )
    (output / "figure-catalog.md").write_text(
        f"""# Figure catalog

## Energy per site versus training step, three seeds

- Files: `figures/energy-per-site-vs-training-step-three-seeds.png`, `.pdf`, `.svg`.
- Data: all {len(SEEDS) * STEPS} rows from seeds {', '.join(map(str, SEEDS))}; no filtering or downsampling.
- Colored lines: individual seed trajectories; black line: three-seed mean.
- Gray band: ±1 sample SD across the three seeds at each optimizer step.

## Step time versus training step, three seeds

- Files: `figures/step-time-vs-training-step-three-seeds.png`, `.pdf`, `.svg`.
- Logarithmic y-axis; each first step includes TensorFlow graph tracing.
- Subsequent steps represent recurring CUDA training cost on one RTX 4090 D.
"""
    )
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
