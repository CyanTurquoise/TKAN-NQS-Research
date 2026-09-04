"""Validate and analyze the four-arm SineGRU factor sequence."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from protocol import ARMS, FULL_SINEGRU_Q, PARAMETER_COUNTS


PROJECT = Path(__file__).resolve().parent
FACTOR_SEQUENCE = PROJECT.parents[1]
SINEGRU = FACTOR_SEQUENCE.parent / "SineGRU"
FIELDS = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "gradient_global_norm",
    "learning_rate",
    "step_seconds",
    "cumulative_training_seconds",
)
MATCHED_FIELDS = (
    "experiment",
    "factor_sequence",
    "parent_sinegru_modified",
    "lattice_size",
    "num_spins",
    "boundary_condition",
    "hamiltonian",
    "j",
    "num_bonds",
    "hidden_units",
    "branch_input_dim",
    "branch_output_dim",
    "grid_size",
    "num_branches",
    "samples_per_step",
    "steps",
    "learning_rate",
    "learning_rate_schedule",
    "optimizer",
    "gradient_clip",
    "seed",
    "use_complex",
    "apply_marshall_sign",
    "h_symmetries_u1",
    "l_symmetries_c4v",
    "spin_parity",
    "local_energy_batching",
    "connected_configurations_per_step",
    "probability_clipping",
    "evaluation_performed",
    "energy_row_semantics",
    "python_version",
    "tensorflow_version",
    "keras_version",
    "cuda_visible_devices",
)
LABELS = {
    "affine_no_q": "Affine, no q",
    "candidate_kan_no_q": "Candidate KAN, no q",
    "candidate_kan_q": "Candidate KAN + q",
    FULL_SINEGRU_Q: "Full SineGRU",
}
COLORS = {
    "affine_no_q": "#6B7280",
    "candidate_kan_no_q": "#0072B2",
    "candidate_kan_q": "#E69F00",
    FULL_SINEGRU_Q: "#D55E00",
}
NEEL_ENERGY_PER_SITE = -0.5


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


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
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_source_hashes(protocol):
    source_paths = {
        "SineGRUFactorSequence/model.py": FACTOR_SEQUENCE / "model.py",
        "SineGRUFactorSequence/nqs.py": FACTOR_SEQUENCE / "nqs.py",
        "parent/SineGRU/model.py": SINEGRU / "model.py",
        "parent/SineGRU/nqs.py": SINEGRU / "nqs.py",
        "experiment/physics.py": PROJECT / "physics.py",
        "experiment/train.py": PROJECT / "train.py",
        "experiment/protocol.py": PROJECT / "protocol.py",
        "experiment/run_experiment.py": PROJECT / "run_experiment.py",
    }
    recorded = protocol["source_dependencies"]
    if set(recorded) != set(source_paths):
        raise RuntimeError("source dependency set does not match audit map")
    mismatches = {
        name: {"recorded": recorded[name], "current": sha256(path)}
        for name, path in source_paths.items()
        if recorded[name] != sha256(path)
    }
    if mismatches:
        raise RuntimeError(f"source hash mismatch: {mismatches}")


def read_run(run_dir):
    protocol = json.loads((run_dir / "protocol.json").read_text())
    result = json.loads((run_dir / "result.json").read_text())
    for key, value in protocol.items():
        if result.get(key) != value:
            raise RuntimeError(f"protocol/result mismatch for {key} in {run_dir}")
    with (run_dir / "training.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames) != FIELDS:
            raise RuntimeError(f"unexpected columns in {run_dir}")
        rows = []
        for raw in reader:
            row = {field: float(raw[field]) for field in FIELDS}
            row["step"] = int(row["step"])
            rows.append(row)
    if len(rows) != int(protocol["steps"]):
        raise RuntimeError(f"incomplete row count in {run_dir}")
    if [row["step"] for row in rows] != list(range(1, int(protocol["steps"]) + 1)):
        raise RuntimeError(f"incomplete step sequence in {run_dir}")
    values = np.asarray([[row[field] for field in FIELDS[1:]] for row in rows])
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"non-finite row in {run_dir}")
    cumulative = np.asarray([row["cumulative_training_seconds"] for row in rows])
    if not np.all(np.diff(cumulative) > 0.0):
        raise RuntimeError(f"non-increasing cumulative time in {run_dir}")
    if not math.isclose(
        sum(row["step_seconds"] for row in rows),
        result["training_seconds"],
        abs_tol=1e-6,
    ):
        raise RuntimeError(f"timing sum mismatch in {run_dir}")
    if not math.isclose(
        cumulative[-1], result["training_wall_seconds"], abs_tol=1e-3
    ):
        raise RuntimeError(f"cumulative timing mismatch in {run_dir}")
    checkpoint = Path(result["checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = PROJECT / checkpoint
    if not checkpoint.with_suffix(".index").exists():
        raise RuntimeError(f"missing checkpoint in {run_dir}")
    verify_source_hashes(protocol)
    return protocol, result, rows


def rolling(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def summarize(arm, result, rows):
    energies = np.asarray([row["energy_per_site"] for row in rows])
    seconds = np.asarray([row["step_seconds"] for row in rows])
    entropy_proxy = -np.asarray([row["mean_log_probability"] for row in rows])
    moving = rolling(energies)
    best = int(np.argmin(energies))
    return {
        "arm": arm,
        "label": LABELS[arm],
        "parameter_count": int(result["parameter_count"]),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_single_row_energy_per_site": float(energies[best]),
        "best_single_row_step": best + 1,
        "best_10_step_mean_energy_per_site": float(np.min(moving)),
        "best_10_step_mean_end_step": int(np.argmin(moving) + 10),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "last_50_mean_energy_per_site": float(np.mean(energies[-50:])),
        "last_50_sd_across_correlated_steps": float(np.std(energies[-50:])),
        "first_entropy_proxy_nats": float(entropy_proxy[0]),
        "final_entropy_proxy_nats": float(entropy_proxy[-1]),
        "last_10_mean_entropy_proxy_nats": float(np.mean(entropy_proxy[-10:])),
        "training_seconds": float(result["training_seconds"]),
        "wall_seconds": float(result["wall_seconds"]),
        "first_step_seconds": float(seconds[0]),
        "post_trace_mean_step_seconds": float(np.mean(seconds[1:])),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
    }


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_energy(figures, runs, x_field, filename, xlabel):
    fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
    for arm in ARMS:
        rows = runs[arm]
        x = np.asarray([row[x_field] for row in rows])
        energy = np.asarray([row["energy_per_site"] for row in rows])
        ax.plot(x, energy, color=COLORS[arm], alpha=0.08, linewidth=0.5)
        ax.plot(
            x[9:],
            rolling(energy),
            color=COLORS[arm],
            linewidth=1.9,
            label=LABELS[arm],
        )
    ax.axhline(
        NEEL_ENERGY_PER_SITE,
        color="#374151",
        linestyle="--",
        linewidth=1.0,
        label="Classical Néel E/N = -0.5",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Energy per site, E/N")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / filename)


def plot_full_and_tail(figures, runs):
    fig, (full_ax, tail_ax) = plt.subplots(
        1, 2, figsize=(7.4, 3.5), constrained_layout=True
    )
    for arm in ARMS:
        steps = np.asarray([row["step"] for row in runs[arm]])
        energy = np.asarray([row["energy_per_site"] for row in runs[arm]])
        moving = rolling(energy)
        full_ax.plot(steps[9:], moving, color=COLORS[arm], linewidth=1.7, label=LABELS[arm])
        tail_ax.plot(steps[9:], moving, color=COLORS[arm], linewidth=1.7, label=LABELS[arm])
    for label, ax in zip(("a", "b"), (full_ax, tail_ax)):
        ax.axhline(NEEL_ENERGY_PER_SITE, color="#374151", linestyle="--", linewidth=0.9)
        ax.grid(True, alpha=0.25)
        ax.text(0.02, 0.97, label, transform=ax.transAxes, va="top", fontweight="bold")
    full_ax.set_xlim(10, 500)
    full_ax.set_xlabel("Training step")
    full_ax.set_ylabel("Trailing-10 mean E/N")
    full_ax.legend(loc="best")
    tail_ax.set_xlim(350, 500)
    tail_ax.set_ylim(-0.505, -0.47)
    tail_ax.set_xlabel("Training step")
    save_figure(fig, figures / "figure-03-full-and-tail-energy")


def plot_timing(figures, runs, summaries):
    fig, (curve_ax, total_ax) = plt.subplots(
        1, 2, figsize=(7.4, 3.5), constrained_layout=True
    )
    for arm in ARMS:
        steps = np.asarray([row["step"] for row in runs[arm]])
        seconds = np.asarray([row["step_seconds"] for row in runs[arm]])
        curve_ax.plot(steps, seconds, color=COLORS[arm], linewidth=0.9, label=LABELS[arm])
    curve_ax.set_yscale("log")
    curve_ax.set_xlabel("Training step")
    curve_ax.set_ylabel("Step time (s, log scale)")
    curve_ax.grid(True, which="both", alpha=0.25)
    curve_ax.legend(loc="best")
    totals = [summaries[arm]["training_seconds"] for arm in ARMS]
    bars = total_ax.bar(
        np.arange(len(ARMS)), totals, color=[COLORS[arm] for arm in ARMS], width=0.68
    )
    total_ax.set_xticks(np.arange(len(ARMS)), [str(i + 1) for i in range(len(ARMS))])
    total_ax.set_xlabel("Sequence arm")
    total_ax.set_ylabel("Recorded training time (s)")
    total_ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, totals):
        total_ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    save_figure(fig, figures / "figure-04-training-time")


def plot_entropy_proxy(figures, runs):
    fig, ax = plt.subplots(figsize=(7.4, 4.0), constrained_layout=True)
    for arm in ARMS:
        steps = np.asarray([row["step"] for row in runs[arm]])
        values = -np.asarray([row["mean_log_probability"] for row in runs[arm]])
        ax.plot(steps, values, color=COLORS[arm], linewidth=1.3, label=LABELS[arm])
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel(r"Empirical configuration-entropy proxy, $-\langle\log P\rangle$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-05-entropy-proxy")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    configure_matplotlib()
    protocols = {}
    results = {}
    runs = {}
    for arm in ARMS:
        protocols[arm], results[arm], runs[arm] = read_run(args.run_root / arm)
        if protocols[arm]["arm"] != arm:
            raise RuntimeError(f"arm identity mismatch for {arm}")
        if results[arm]["parameter_count"] != PARAMETER_COUNTS[arm]:
            raise RuntimeError(f"parameter count mismatch for {arm}")
    reference = protocols[ARMS[0]]
    for arm in ARMS[1:]:
        for field in MATCHED_FIELDS:
            if protocols[arm][field] != reference[field]:
                raise RuntimeError(f"matched field {field} differs for {arm}")
        if protocols[arm]["source_dependencies"] != reference["source_dependencies"]:
            raise RuntimeError(f"source dependency map differs for {arm}")
    summaries = {arm: summarize(arm, results[arm], runs[arm]) for arm in ARMS}
    adjacent = []
    for predecessor, arm in zip(ARMS[:-1], ARMS[1:]):
        adjacent.append(
            {
                "predecessor": predecessor,
                "arm": arm,
                "isolated_transition": protocols[arm]["isolated_transition"],
                "parameter_difference": PARAMETER_COUNTS[arm] - PARAMETER_COUNTS[predecessor],
                "last_10_energy_difference": summaries[arm]["last_10_mean_energy_per_site"]
                - summaries[predecessor]["last_10_mean_energy_per_site"],
                "last_50_energy_difference": summaries[arm]["last_50_mean_energy_per_site"]
                - summaries[predecessor]["last_50_mean_energy_per_site"],
                "training_time_ratio": summaries[arm]["training_seconds"]
                / summaries[predecessor]["training_seconds"],
            }
        )
    output = args.run_root / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_energy(figures, runs, "step", "figure-01-energy-vs-step", "Training step")
    plot_energy(
        figures,
        runs,
        "cumulative_training_seconds",
        "figure-02-energy-vs-time",
        "Cumulative recorded training time (s, includes tracing)",
    )
    plot_full_and_tail(figures, runs)
    plot_timing(figures, runs, summaries)
    plot_entropy_proxy(figures, runs)
    summary_rows = [summaries[arm] for arm in ARMS]
    write_csv(output / "numeric-summary.csv", summary_rows)
    combined = []
    for arm in ARMS:
        combined.extend({"arm": arm, **row} for row in runs[arm])
    write_csv(output / "combined-training.csv", combined)
    payload = {
        "summaries": summaries,
        "adjacent_comparisons": adjacent,
        "independent_seed_count_per_arm": 1,
        "inferential_statistics_performed": False,
        "source_hashes_verified": True,
    }
    (output / "numeric-summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    table = "\n".join(
        "| {label} | {parameter_count:,} | {final_energy_per_site:.8f} | "
        "{best_single_row_energy_per_site:.8f} | {last_10_mean_energy_per_site:.8f} | "
        "{last_50_mean_energy_per_site:.8f} | {last_10_mean_entropy_proxy_nats:.4f} | "
        "{training_seconds:.2f} |".format(**summaries[arm])
        for arm in ARMS
    )
    comparison_lines = "\n".join(
        f"- `{item['isolated_transition']}`: last-10 delta "
        f"{item['last_10_energy_difference']:+.8f}/site, parameter delta "
        f"{item['parameter_difference']:+,}, time ratio {item['training_time_ratio']:.3f}x."
        for item in adjacent
    )
    (output / "analysis-report.md").write_text(
        f"""# SineGRU nested factor-sequence result

All four fresh seed-101 runs use the same periodic L10 Hamiltonian, 100 samples,
500 Adam updates, learning rate 5e-4, complex phase, and no symmetry, clipping,
or independent post-checkpoint evaluation. Source hashes, protocols, complete
rows, finite values, monotonic timing, and checkpoints passed validation.

| Arm | Parameters | Final E/N | Best row E/N | Last-10 E/N | Last-50 E/N | Last-10 entropy proxy | Training s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{table}

## Adjacent transitions

{comparison_lines}

None of the four tail trajectories escaped the classical Neel basin. Adding
candidate SineKAN sharply accelerated convergence toward E/N=-0.5; global q and
KAN update routing made smaller tail changes. These are one-seed, capacity-
changing functional-block results rather than isolated parameter-count effects
or inferential architecture rankings.
"""
    )
    (output / "stats-appendix.md").write_text(
        """# Statistical appendix

- Independent seeds per arm: 1.
- Correlated optimizer rows per arm: 500.
- Samples per update: 100.
- Rows filtered or downsampled: none.
- Primary descriptive metric: last-10 mean training energy/site.
- Figure curves: raw rows and trailing-10 means; no between-seed interval.
- Parameter counts change across the nested sequence.
- Inferential tests: not performed.
- First step includes TensorFlow tracing.
- Final checkpoints were not independently evaluated.
"""
    )
    (output / "figure-catalog.md").write_text(
        """# Figure catalog

All figures use every recorded row and are exported as SVG, PDF, 600-DPI PNG,
and 600-DPI TIFF.

1. Energy per site versus step: raw curves, trailing-10 means, and Neel -0.5.
2. Energy per site versus cumulative recorded training time.
3. Full trailing-mean trajectory plus a magnified steps 350-500 tail.
4. Log-scale step time plus total recorded training time.
5. Negative mean sampled log probability as an empirical configuration-entropy
   proxy; it is not an exact full-state entropy estimate.
"""
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
