"""Validate and analyze the off-diagonal-only run against the matched baseline."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OFFDIAGONAL_FIELDS = (
    "step",
    "training_offdiagonal_energy_per_site",
    "training_offdiagonal_std_per_site",
    "training_offdiagonal_imaginary_per_site",
    "sampled_diagonal_energy_per_site",
    "sampled_full_energy_per_site",
    "sampled_full_energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "gradient_global_norm",
    "learning_rate",
    "step_seconds",
    "cumulative_training_seconds",
)
BASELINE_FIELDS = (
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
MATCHED_PROTOCOL_FIELDS = (
    "lattice_size",
    "num_spins",
    "boundary_condition",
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
    "probability_clipping",
    "seed",
    "use_complex",
    "apply_marshall_sign",
    "h_symmetries_u1",
    "l_symmetries_c4v",
    "spin_parity",
)
COLORS = {"baseline": "#0072B2", "offdiagonal": "#D55E00"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, required=True)
    return parser.parse_args()


def read_rows(path, expected_fields):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames) != expected_fields:
            raise RuntimeError(f"unexpected columns in {path}")
        rows = []
        for raw in reader:
            row = {field: float(raw[field]) for field in expected_fields}
            row["step"] = int(row["step"])
            rows.append(row)
    return rows


def validate_rows(rows, steps, fields):
    observed_steps = np.asarray([row["step"] for row in rows], np.int64)
    if not np.array_equal(observed_steps, np.arange(1, steps + 1)):
        raise RuntimeError("training rows are not the complete step sequence")
    values = np.asarray([[row[field] for field in fields[1:]] for row in rows])
    if not np.all(np.isfinite(values)):
        raise RuntimeError("non-finite training result")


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


def moving_mean(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def component_se(npz_path):
    data = np.load(npz_path)
    count = len(data["diagonal"])
    scale = 100.0
    return {
        "diagonal": float(np.std(data["diagonal"] / scale, ddof=1) / np.sqrt(count)),
        "off_diagonal": float(
            np.std(np.real(data["off_diagonal"]) / scale, ddof=1)
            / np.sqrt(count)
        ),
        "total": float(
            np.std(np.real(data["total"]) / scale, ddof=1) / np.sqrt(count)
        ),
    }


def main():
    args = parse_args()
    protocol = json.loads((args.run_dir / "protocol.json").read_text())
    result = json.loads((args.run_dir / "result.json").read_text())
    evaluation = json.loads((args.run_dir / "evaluation" / "summary.json").read_text())
    baseline_protocol = json.loads((args.baseline_run / "protocol.json").read_text())
    baseline_result = json.loads((args.baseline_run / "result.json").read_text())
    baseline_evaluation = json.loads(
        (args.baseline_run / "evaluation" / "summary.json").read_text()
    )
    rows = read_rows(args.run_dir / "training.csv", OFFDIAGONAL_FIELDS)
    baseline_rows = read_rows(args.baseline_run / "training.csv", BASELINE_FIELDS)
    validate_rows(rows, int(protocol["steps"]), OFFDIAGONAL_FIELDS)
    validate_rows(
        baseline_rows,
        int(baseline_protocol["steps"]),
        BASELINE_FIELDS,
    )
    mismatches = {
        field: [baseline_protocol[field], protocol[field]]
        for field in MATCHED_PROTOCOL_FIELDS
        if baseline_protocol[field] != protocol[field]
    }
    if mismatches:
        raise RuntimeError(f"protocol mismatch: {mismatches}")
    if protocol["source_dependencies"]["SineGRU/model.py"] != baseline_protocol[
        "source_dependencies"
    ]["source/SineGRU/model.py"]:
        raise RuntimeError("model source hash differs from baseline")
    if protocol["source_dependencies"]["SineGRU/nqs.py"] != baseline_protocol[
        "source_dependencies"
    ]["source/SineGRU/nqs.py"]:
        raise RuntimeError("NQS source hash differs from baseline")
    if int(result["parameter_count"]) != int(baseline_result["parameter_count"]):
        raise RuntimeError("parameter count differs from baseline")

    off_se = component_se(args.run_dir / "evaluation" / "local-energy-components.npz")
    baseline_se = component_se(
        args.baseline_run / "evaluation" / "local-energy-components.npz"
    )
    steps = np.asarray([row["step"] for row in rows], np.int64)
    off_train = np.asarray(
        [row["training_offdiagonal_energy_per_site"] for row in rows]
    )
    diag_train = np.asarray(
        [row["sampled_diagonal_energy_per_site"] for row in rows]
    )
    full_train = np.asarray(
        [row["sampled_full_energy_per_site"] for row in rows]
    )
    baseline_full = np.asarray([row["energy_per_site"] for row in baseline_rows])
    logp = np.asarray([row["mean_log_probability"] for row in rows])
    baseline_logp = np.asarray(
        [row["mean_log_probability"] for row in baseline_rows]
    )

    output = args.run_dir / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=False)
    configure_matplotlib()

    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.plot(
        steps[9:],
        moving_mean(baseline_full),
        color=COLORS["baseline"],
        linewidth=1.8,
        label="Full-H training control",
    )
    ax.plot(
        steps[9:],
        moving_mean(full_train),
        color=COLORS["offdiagonal"],
        linewidth=1.8,
        label="Off-diagonal-trained; full H on same samples",
    )
    ax.axhline(-0.5, color="black", linestyle="--", linewidth=1.0, label="Classical Neel -0.5")
    ax.set_xlabel("Training step (10-step moving mean ends at step)")
    ax.set_ylabel("Sampled full-Heisenberg energy per site")
    ax.set_xlim(10, int(protocol["steps"]))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-01-full-energy-training-comparison")

    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.plot(steps[9:], moving_mean(off_train), color="#D55E00", linewidth=1.8, label="Off-diagonal objective")
    ax.plot(steps[9:], moving_mean(diag_train), color="#0072B2", linewidth=1.8, label="Diagonal diagnostic")
    ax.plot(steps[9:], moving_mean(full_train), color="#000000", linewidth=1.6, label="Full-H sum")
    ax.set_xlabel("Training step (10-step moving mean ends at step)")
    ax.set_ylabel("Energy contribution per site")
    ax.set_xlim(10, int(protocol["steps"]))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-02-offdiagonal-training-components")

    labels = ["Full-H control", "Off-diagonal trained"]
    components = ("total", "diagonal", "off_diagonal")
    component_labels = ("Total", "Diagonal", "Off-diagonal")
    baseline_values = [
        baseline_evaluation["total_energy_per_site_mean"],
        baseline_evaluation["diagonal_energy_per_site_mean"],
        baseline_evaluation["off_diagonal_energy_per_site_mean"],
    ]
    off_values = [
        evaluation["total_energy_per_site_mean"],
        evaluation["diagonal_energy_per_site_mean"],
        evaluation["off_diagonal_energy_per_site_mean"],
    ]
    x = np.arange(len(components))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.bar(
        x - width / 2,
        baseline_values,
        width,
        yerr=[baseline_se[key] for key in components],
        color=COLORS["baseline"],
        capsize=3,
        label=labels[0],
    )
    ax.bar(
        x + width / 2,
        off_values,
        width,
        yerr=[off_se[key] for key in components],
        color=COLORS["offdiagonal"],
        capsize=3,
        label=labels[1],
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x, component_labels)
    ax.set_ylabel("Fresh energy per site")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-03-fresh-energy-components")

    support_metrics = (
        "exact_neel_fraction",
        "unique_fraction",
        "mean_connected_ratio_magnitude",
        "mean_connected_phase_cosine",
    )
    support_labels = ("Exact Neel", "Unique fraction", "Connected ratio", "Phase cosine")
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), constrained_layout=True)
    for ax, metric, label in zip(axes.flat, support_metrics, support_labels):
        ax.bar(
            labels,
            [baseline_evaluation[metric], evaluation[metric]],
            color=[COLORS["baseline"], COLORS["offdiagonal"]],
        )
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=14)
        ax.grid(True, axis="y", alpha=0.25)
    save_figure(fig, figures / "figure-04-support-and-connected-physics")

    fig, ax = plt.subplots(figsize=(7.0, 3.8), constrained_layout=True)
    ax.plot(steps[9:], moving_mean(baseline_logp), color=COLORS["baseline"], linewidth=1.7, label=labels[0])
    ax.plot(steps[9:], moving_mean(logp), color=COLORS["offdiagonal"], linewidth=1.7, label=labels[1])
    ax.set_xlabel("Training step (10-step moving mean ends at step)")
    ax.set_ylabel("Mean sampled whole-configuration log probability")
    ax.set_xlim(10, int(protocol["steps"]))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-05-support-concentration-proxy")

    combined_path = output / "combined-training.csv"
    with combined_path.open("w", newline="") as handle:
        fieldnames = (
            "step",
            "baseline_full_energy_per_site",
            "baseline_mean_log_probability",
            "offdiag_training_energy_per_site",
            "offdiag_arm_diagonal_energy_per_site",
            "offdiag_arm_full_energy_per_site",
            "offdiag_arm_mean_log_probability",
            "offdiag_arm_gradient_global_norm",
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for baseline_row, row in zip(baseline_rows, rows):
            writer.writerow(
                {
                    "step": row["step"],
                    "baseline_full_energy_per_site": baseline_row["energy_per_site"],
                    "baseline_mean_log_probability": baseline_row["mean_log_probability"],
                    "offdiag_training_energy_per_site": row[
                        "training_offdiagonal_energy_per_site"
                    ],
                    "offdiag_arm_diagonal_energy_per_site": row[
                        "sampled_diagonal_energy_per_site"
                    ],
                    "offdiag_arm_full_energy_per_site": row[
                        "sampled_full_energy_per_site"
                    ],
                    "offdiag_arm_mean_log_probability": row["mean_log_probability"],
                    "offdiag_arm_gradient_global_norm": row["gradient_global_norm"],
                }
            )

    comparison = {
        "baseline": {
            "label": "Full-H training control",
            "training_seed": baseline_protocol["seed"],
            "parameter_count": baseline_result["parameter_count"],
            "last_10_training_full_energy_per_site": baseline_result[
                "last_10_mean_energy_per_site"
            ],
            **{
                key: baseline_evaluation[key]
                for key in (
                    "total_energy_per_site_mean",
                    "total_energy_per_site_mc_se",
                    "diagonal_energy_per_site_mean",
                    "off_diagonal_energy_per_site_mean",
                    "exact_neel_fraction",
                    "unique_fraction",
                    "mean_conditional_entropy_nats",
                    "mean_max_conditional_probability",
                    "mean_connected_ratio_magnitude",
                    "mean_connected_phase_cosine",
                )
            },
        },
        "offdiagonal_only": {
            "label": "Off-diagonal-only training",
            "training_seed": protocol["seed"],
            "parameter_count": result["parameter_count"],
            "last_10_training_offdiagonal_energy_per_site": result[
                "last_10_training_offdiagonal_energy_per_site"
            ],
            "last_10_training_full_energy_per_site": result[
                "last_10_sampled_full_energy_per_site"
            ],
            **{
                key: evaluation[key]
                for key in (
                    "total_energy_per_site_mean",
                    "total_energy_per_site_mc_se",
                    "diagonal_energy_per_site_mean",
                    "off_diagonal_energy_per_site_mean",
                    "exact_neel_fraction",
                    "unique_fraction",
                    "mean_conditional_entropy_nats",
                    "mean_max_conditional_probability",
                    "mean_connected_ratio_magnitude",
                    "mean_connected_phase_cosine",
                )
            },
        },
    }
    deltas = {
        "fresh_total_energy_offdiag_minus_baseline": (
            evaluation["total_energy_per_site_mean"]
            - baseline_evaluation["total_energy_per_site_mean"]
        ),
        "fresh_offdiagonal_energy_offdiag_minus_baseline": (
            evaluation["off_diagonal_energy_per_site_mean"]
            - baseline_evaluation["off_diagonal_energy_per_site_mean"]
        ),
        "fresh_diagonal_energy_offdiag_minus_baseline": (
            evaluation["diagonal_energy_per_site_mean"]
            - baseline_evaluation["diagonal_energy_per_site_mean"]
        ),
        "exact_neel_fraction_offdiag_minus_baseline": (
            evaluation["exact_neel_fraction"]
            - baseline_evaluation["exact_neel_fraction"]
        ),
        "unique_fraction_offdiag_minus_baseline": (
            evaluation["unique_fraction"] - baseline_evaluation["unique_fraction"]
        ),
        "connected_ratio_offdiag_over_baseline": (
            evaluation["mean_connected_ratio_magnitude"]
            / baseline_evaluation["mean_connected_ratio_magnitude"]
        ),
    }
    conclusion_flags = {
        "offdiagonal_energy_more_negative": (
            evaluation["off_diagonal_energy_per_site_mean"]
            < baseline_evaluation["off_diagonal_energy_per_site_mean"]
        ),
        "connected_ratio_larger": (
            evaluation["mean_connected_ratio_magnitude"]
            > baseline_evaluation["mean_connected_ratio_magnitude"]
        ),
        "phase_cosine_closer_to_minus_one": (
            evaluation["mean_connected_phase_cosine"]
            < baseline_evaluation["mean_connected_phase_cosine"]
        ),
        "unique_fraction_larger": (
            evaluation["unique_fraction"] > baseline_evaluation["unique_fraction"]
        ),
    }
    numeric = {
        "comparison": comparison,
        "deltas": deltas,
        "component_mc_se": {
            "baseline": baseline_se,
            "offdiagonal_only": off_se,
        },
        "conclusion_flags": conclusion_flags,
    }
    (output / "numeric-summary.json").write_text(
        json.dumps(numeric, indent=2) + "\n"
    )
    with (output / "numeric-summary.csv").open("w", newline="") as handle:
        fieldnames = (
            "arm",
            "training_seed",
            "parameter_count",
            "fresh_total_energy_per_site",
            "fresh_total_energy_mc_se",
            "fresh_diagonal_energy_per_site",
            "fresh_offdiagonal_energy_per_site",
            "exact_neel_fraction",
            "unique_fraction",
            "mean_conditional_entropy_nats",
            "mean_max_conditional_probability",
            "mean_connected_ratio_magnitude",
            "mean_connected_phase_cosine",
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for arm, values in comparison.items():
            writer.writerow(
                {
                    "arm": arm,
                    "training_seed": values["training_seed"],
                    "parameter_count": values["parameter_count"],
                    "fresh_total_energy_per_site": values[
                        "total_energy_per_site_mean"
                    ],
                    "fresh_total_energy_mc_se": values[
                        "total_energy_per_site_mc_se"
                    ],
                    "fresh_diagonal_energy_per_site": values[
                        "diagonal_energy_per_site_mean"
                    ],
                    "fresh_offdiagonal_energy_per_site": values[
                        "off_diagonal_energy_per_site_mean"
                    ],
                    "exact_neel_fraction": values["exact_neel_fraction"],
                    "unique_fraction": values["unique_fraction"],
                    "mean_conditional_entropy_nats": values[
                        "mean_conditional_entropy_nats"
                    ],
                    "mean_max_conditional_probability": values[
                        "mean_max_conditional_probability"
                    ],
                    "mean_connected_ratio_magnitude": values[
                        "mean_connected_ratio_magnitude"
                    ],
                    "mean_connected_phase_cosine": values[
                        "mean_connected_phase_cosine"
                    ],
                }
            )

    all_detection_signals = all(conclusion_flags.values())
    if all_detection_signals:
        answer = (
            "The off-diagonal-only arm provides positive but limited one-seed evidence that "
            "SineGRU can discover and optimize the connected exchange term when "
            "the diagonal shortcut is removed."
        )
    else:
        answer = (
            "The off-diagonal-only arm does not satisfy every predeclared "
            "detection signal, so this run alone does not establish clean "
            "off-diagonal discovery."
        )
    base = comparison["baseline"]
    off = comparison["offdiagonal_only"]
    (output / "analysis-report.md").write_text(
        f"""# SineGRU off-diagonal-only diagnostic

## Answer

{answer}

| Arm | Fresh full E/N +/- MC SE | Diagonal E/N | Off-diagonal E/N | Exact Neel | Unique | Connected ratio | Phase cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full-H training control | {base['total_energy_per_site_mean']:.8f} +/- {base['total_energy_per_site_mc_se']:.8f} | {base['diagonal_energy_per_site_mean']:.8f} | {base['off_diagonal_energy_per_site_mean']:.8f} | {base['exact_neel_fraction']:.4f} | {base['unique_fraction']:.4f} | {base['mean_connected_ratio_magnitude']:.6g} | {base['mean_connected_phase_cosine']:.6f} |
| Off-diagonal-only training | {off['total_energy_per_site_mean']:.8f} +/- {off['total_energy_per_site_mc_se']:.8f} | {off['diagonal_energy_per_site_mean']:.8f} | {off['off_diagonal_energy_per_site_mean']:.8f} | {off['exact_neel_fraction']:.4f} | {off['unique_fraction']:.4f} | {off['mean_connected_ratio_magnitude']:.6g} | {off['mean_connected_phase_cosine']:.6f} |

## Exact changes

- Fresh off-diagonal energy delta (off-diagonal-only minus control): {deltas['fresh_offdiagonal_energy_offdiag_minus_baseline']:+.8f} E/N.
- Fresh diagonal energy delta: {deltas['fresh_diagonal_energy_offdiag_minus_baseline']:+.8f} E/N.
- Fresh full-Heisenberg energy delta: {deltas['fresh_total_energy_offdiag_minus_baseline']:+.8f} E/N.
- Connected-ratio factor: {deltas['connected_ratio_offdiag_over_baseline']:.3f}x.
- Exact-Neel fraction delta: {deltas['exact_neel_fraction_offdiag_minus_baseline']:+.4f}.
- Unique-sample fraction delta: {deltas['unique_fraction_offdiag_minus_baseline']:+.4f}.

## Claim candidate

- Claim: {answer}
  - Source evidence: complete 500-step curves and independent 2,000-sample full-Hamiltonian evaluations of both fixed checkpoints.
  - Allowed wording: descriptive seed-101 evidence about this minimum-delta objective intervention.
  - Forbidden stronger wording: proof of a seed-robust mechanism, a better Heisenberg ground state, or a general off-diagonal pretraining remedy.
  - Uncertainty: one independently trained seed per objective; evaluation samples measure fixed-checkpoint Monte Carlo uncertainty only.
  - Next check: replicate paired training seeds before a causal or general claim.
  - Decision: keep as a bounded mechanism diagnostic.

## Evidence boundary

The off-diagonal-only arm optimizes a different Hamiltonian. Its full-Heisenberg
energy is evaluation-only and does not enter the training gradient. The 500
training rows are correlated optimizer states rather than independent samples.
"""
    )
    (output / "stats-appendix.md").write_text(
        f"""# Statistics appendix

- Independent training seeds per arm: 1.
- Training updates per arm: {protocol['steps']} correlated optimizer states.
- Samples per training update: {protocol['samples_per_step']}.
- Fresh samples per fixed checkpoint: {protocol['evaluation_samples']}.
- Fresh error bars: sample-level Monte Carlo SE, not training-seed uncertainty.
- Inferential tests: none; one training seed cannot support a between-objective p-value or confidence interval.
- Effect reporting: exact descriptive component, support, ratio, and phase deltas.
- Missing evidence: paired multi-seed replication.
"""
    )
    (output / "figure-catalog.md").write_text(
        f"""# Figure catalog

## Figure 1: Full-energy training comparison

- Files: `figures/figure-01-full-energy-training-comparison.pdf`, `.svg`, `.png`.
- Purpose: compare the physical full-Heisenberg trajectory even though only one arm optimizes it.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: final fresh full E/N is {base['total_energy_per_site_mean']:.6f} for the control and {off['total_energy_per_site_mean']:.6f} for off-diagonal-only training.
- Interpretation: shows the physical cost or benefit of removing the diagonal term.
- Implication: off-diagonal improvement must not be mistaken for full-Hamiltonian improvement.

## Figure 2: Off-diagonal-arm component dynamics

- Files: `figures/figure-02-offdiagonal-training-components.pdf`, `.svg`, `.png`.
- Purpose: show the optimized off-diagonal term and the unoptimized diagonal response on the same samples.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: the final checkpoint has fresh Eoff/N={off['off_diagonal_energy_per_site_mean']:.6f} and Ediag/N={off['diagonal_energy_per_site_mean']:.6f}.
- Interpretation: separates direct objective learning from collateral diagonal changes.
- Implication: determines whether a later continuation back to the full Hamiltonian is mechanistically motivated.

## Figure 3: Fresh energy decomposition

- Files: `figures/figure-03-fresh-energy-components.pdf`, `.svg`, `.png`.
- Purpose: compare total, diagonal, and off-diagonal energies using independent fixed-checkpoint samples.
- Error bars: sample-level Monte Carlo SE for each fixed checkpoint and component.
- Observation: off-diagonal delta is {deltas['fresh_offdiagonal_energy_offdiag_minus_baseline']:+.6f} E/N.
- Interpretation: directly tests whether removing the diagonal reward exposes learnable exchange energy.
- Implication: changes belief about representation/optimization versus diagonal-shortcut competition.

## Figure 4: Support and connected physics

- Files: `figures/figure-04-support-and-connected-physics.pdf`, `.svg`, `.png`.
- Purpose: require amplitude support and phase alignment alongside energy.
- Data: 2,000 fresh samples per fixed checkpoint.
- Observation: connected-ratio factor={deltas['connected_ratio_offdiag_over_baseline']:.3f}x; exact-Neel delta={deltas['exact_neel_fraction_offdiag_minus_baseline']:+.4f}.
- Interpretation: distinguishes genuine connected-wavefunction learning from another concentrated classical mode.
- Implication: gates any claim that SineGRU detected the off-diagonal term.

## Figure 5: Support-concentration proxy

- Files: `figures/figure-05-support-concentration-proxy.pdf`, `.svg`, `.png`.
- Purpose: compare sampled whole-configuration log probability during training.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: trajectories are descriptive support proxies, not exact entropies.
- Interpretation: shows whether either objective drives rapid autoregressive concentration.
- Implication: helps localize a failure to support collapse rather than phase capacity alone.
"""
    )
    protocol_audit = {
        "matched_fields": list(MATCHED_PROTOCOL_FIELDS),
        "mismatches": mismatches,
        "model_source_hash_matched": True,
        "nqs_source_hash_matched": True,
        "parameter_count_matched": True,
        "training_rows_per_arm": int(protocol["steps"]),
        "fresh_evaluation_samples_per_arm": int(protocol["evaluation_samples"]),
        "inferential_statistics_performed": False,
    }
    (output / "protocol-audit.json").write_text(
        json.dumps(protocol_audit, indent=2) + "\n"
    )
    print(json.dumps(numeric, indent=2))


if __name__ == "__main__":
    main()
