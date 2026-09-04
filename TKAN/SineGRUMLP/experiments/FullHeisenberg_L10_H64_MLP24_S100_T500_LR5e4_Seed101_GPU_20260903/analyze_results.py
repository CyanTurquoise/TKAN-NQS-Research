"""Analyze SineGRUMLP against the matched native SineKAN control."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MLP_FIELDS = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "diagonal_energy_per_site",
    "off_diagonal_energy_per_site",
    "off_diagonal_energy_imaginary_per_site",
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
COMMON_FIELDS = (
    "lattice_size",
    "num_spins",
    "boundary_condition",
    "num_bonds",
    "hidden_units",
    "branch_input_dim",
    "branch_output_dim",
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
COLORS = {"sinekan": "#0072B2", "mlp": "#D55E00"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, required=True)
    return parser.parse_args()


def read_rows(path, fields):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames) != fields:
            raise RuntimeError(f"unexpected columns in {path}")
        rows = []
        for raw in reader:
            row = {field: float(raw[field]) for field in fields}
            row["step"] = int(row["step"])
            rows.append(row)
    return rows


def validate_rows(rows, steps, fields):
    observed = np.asarray([row["step"] for row in rows], np.int64)
    if not np.array_equal(observed, np.arange(1, steps + 1)):
        raise RuntimeError("incomplete step sequence")
    values = np.asarray([[row[field] for field in fields[1:]] for row in rows])
    if not np.all(np.isfinite(values)):
        raise RuntimeError("non-finite training values")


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


def component_se(path, num_spins):
    data = np.load(path)
    count = len(data["diagonal"])
    return {
        "total": float(
            np.std(np.real(data["total"]) / num_spins, ddof=1) / np.sqrt(count)
        ),
        "diagonal": float(
            np.std(data["diagonal"] / num_spins, ddof=1) / np.sqrt(count)
        ),
        "off_diagonal": float(
            np.std(np.real(data["off_diagonal"]) / num_spins, ddof=1)
            / np.sqrt(count)
        ),
    }


def main():
    args = parse_args()
    protocol = json.loads((args.run_dir / "protocol.json").read_text())
    result = json.loads((args.run_dir / "result.json").read_text())
    evaluation = json.loads((args.run_dir / "evaluation/summary.json").read_text())
    baseline_protocol = json.loads((args.baseline_run / "protocol.json").read_text())
    baseline_result = json.loads((args.baseline_run / "result.json").read_text())
    baseline_evaluation = json.loads(
        (args.baseline_run / "evaluation/summary.json").read_text()
    )
    rows = read_rows(args.run_dir / "training.csv", MLP_FIELDS)
    baseline_rows = read_rows(args.baseline_run / "training.csv", BASELINE_FIELDS)
    validate_rows(rows, int(protocol["steps"]), MLP_FIELDS)
    validate_rows(baseline_rows, int(baseline_protocol["steps"]), BASELINE_FIELDS)
    mismatches = {
        field: [baseline_protocol[field], protocol[field]]
        for field in COMMON_FIELDS
        if baseline_protocol[field] != protocol[field]
    }
    if mismatches:
        raise RuntimeError(f"protocol mismatch: {mismatches}")
    if baseline_protocol["grid_size"] != protocol["replaced_grid_size"]:
        raise RuntimeError("replaced SineKAN grid provenance mismatch")
    if protocol["chunking"] or protocol["fallback"]:
        raise RuntimeError("chunking or fallback is enabled")
    if int(result["parameter_count"]) != int(baseline_result["parameter_count"]):
        raise RuntimeError("trainable parameter count differs")
    if not protocol["initialization_summary"]["all_shared_tensors_bitwise_equal"]:
        raise RuntimeError("shared initialization is not bitwise paired")
    if protocol["source_dependencies"]["SineGRU/model.py"] != baseline_protocol[
        "source_dependencies"
    ]["source/SineGRU/model.py"]:
        raise RuntimeError("parent model source differs")
    if protocol["source_dependencies"]["SineGRU/nqs.py"] != baseline_protocol[
        "source_dependencies"
    ]["source/SineGRU/nqs.py"]:
        raise RuntimeError("parent NQS source differs")

    num_spins = int(protocol["num_spins"])
    mlp_se = component_se(
        args.run_dir / "evaluation/local-energy-components.npz",
        num_spins,
    )
    baseline_se = component_se(
        args.baseline_run / "evaluation/local-energy-components.npz",
        num_spins,
    )
    steps = np.asarray([row["step"] for row in rows])
    mlp_energy = np.asarray([row["energy_per_site"] for row in rows])
    mlp_diag = np.asarray([row["diagonal_energy_per_site"] for row in rows])
    mlp_off = np.asarray([row["off_diagonal_energy_per_site"] for row in rows])
    mlp_logp = np.asarray([row["mean_log_probability"] for row in rows])
    baseline_energy = np.asarray([row["energy_per_site"] for row in baseline_rows])
    baseline_logp = np.asarray(
        [row["mean_log_probability"] for row in baseline_rows]
    )

    output = args.run_dir / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=False)
    configure_matplotlib()

    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.plot(steps[9:], moving_mean(baseline_energy), color=COLORS["sinekan"], linewidth=1.8, label="SineKAN control")
    ax.plot(steps[9:], moving_mean(mlp_energy), color=COLORS["mlp"], linewidth=1.8, label="Matched MLP")
    ax.axhline(-0.5, color="black", linestyle="--", linewidth=1.0, label="Classical Neel -0.5")
    ax.set_xlabel("Training step (10-step moving mean ends at step)")
    ax.set_ylabel("Full-Heisenberg energy per site")
    ax.set_xlim(10, int(protocol["steps"]))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-01-energy-training-comparison")

    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.plot(steps[9:], moving_mean(mlp_energy), color="black", linewidth=1.7, label="Total")
    ax.plot(steps[9:], moving_mean(mlp_diag), color="#0072B2", linewidth=1.7, label="Diagonal")
    ax.plot(steps[9:], moving_mean(mlp_off), color="#D55E00", linewidth=1.7, label="Off-diagonal")
    ax.set_xlabel("Training step (10-step moving mean ends at step)")
    ax.set_ylabel("MLP energy contribution per site")
    ax.set_xlim(10, int(protocol["steps"]))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-02-mlp-energy-components")

    labels = ["SineKAN control", "Matched MLP"]
    component_keys = ("total", "diagonal", "off_diagonal")
    component_labels = ("Total", "Diagonal", "Off-diagonal")
    baseline_values = [
        baseline_evaluation["total_energy_per_site_mean"],
        baseline_evaluation["diagonal_energy_per_site_mean"],
        baseline_evaluation["off_diagonal_energy_per_site_mean"],
    ]
    mlp_values = [
        evaluation["total_energy_per_site_mean"],
        evaluation["diagonal_energy_per_site_mean"],
        evaluation["off_diagonal_energy_per_site_mean"],
    ]
    x = np.arange(3)
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.bar(x - width / 2, baseline_values, width, yerr=[baseline_se[key] for key in component_keys], capsize=3, color=COLORS["sinekan"], label=labels[0])
    ax.bar(x + width / 2, mlp_values, width, yerr=[mlp_se[key] for key in component_keys], capsize=3, color=COLORS["mlp"], label=labels[1])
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
        ax.bar(labels, [baseline_evaluation[metric], evaluation[metric]], color=[COLORS["sinekan"], COLORS["mlp"]])
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=14)
        ax.grid(True, axis="y", alpha=0.25)
    save_figure(fig, figures / "figure-04-support-and-connected-physics")

    fig, ax = plt.subplots(figsize=(7.0, 3.8), constrained_layout=True)
    ax.plot(steps[9:], moving_mean(baseline_logp), color=COLORS["sinekan"], linewidth=1.7, label=labels[0])
    ax.plot(steps[9:], moving_mean(mlp_logp), color=COLORS["mlp"], linewidth=1.7, label=labels[1])
    ax.set_xlabel("Training step (10-step moving mean ends at step)")
    ax.set_ylabel("Mean sampled whole-configuration log probability")
    ax.set_xlim(10, int(protocol["steps"]))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-05-support-concentration-proxy")

    with (output / "combined-training.csv").open("w", newline="") as handle:
        fields = (
            "step",
            "sinekan_energy_per_site",
            "sinekan_mean_log_probability",
            "mlp_energy_per_site",
            "mlp_diagonal_energy_per_site",
            "mlp_off_diagonal_energy_per_site",
            "mlp_mean_log_probability",
            "mlp_gradient_global_norm",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for base_row, mlp_row in zip(baseline_rows, rows):
            writer.writerow(
                {
                    "step": mlp_row["step"],
                    "sinekan_energy_per_site": base_row["energy_per_site"],
                    "sinekan_mean_log_probability": base_row["mean_log_probability"],
                    "mlp_energy_per_site": mlp_row["energy_per_site"],
                    "mlp_diagonal_energy_per_site": mlp_row["diagonal_energy_per_site"],
                    "mlp_off_diagonal_energy_per_site": mlp_row["off_diagonal_energy_per_site"],
                    "mlp_mean_log_probability": mlp_row["mean_log_probability"],
                    "mlp_gradient_global_norm": mlp_row["gradient_global_norm"],
                }
            )

    comparison = {
        "sinekan_control": {
            "label": labels[0],
            "last_10_training_energy_per_site": baseline_result[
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
        "mlp_replacement": {
            "label": labels[1],
            "last_10_training_energy_per_site": result[
                "last_10_mean_energy_per_site"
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
    base = comparison["sinekan_control"]
    mlp = comparison["mlp_replacement"]
    deltas = {
        "fresh_total_energy_mlp_minus_sinekan": mlp[
            "total_energy_per_site_mean"
        ]
        - base["total_energy_per_site_mean"],
        "fresh_diagonal_energy_mlp_minus_sinekan": mlp[
            "diagonal_energy_per_site_mean"
        ]
        - base["diagonal_energy_per_site_mean"],
        "fresh_off_diagonal_energy_mlp_minus_sinekan": mlp[
            "off_diagonal_energy_per_site_mean"
        ]
        - base["off_diagonal_energy_per_site_mean"],
        "exact_neel_fraction_mlp_minus_sinekan": mlp["exact_neel_fraction"]
        - base["exact_neel_fraction"],
        "unique_fraction_mlp_minus_sinekan": mlp["unique_fraction"]
        - base["unique_fraction"],
    }
    numeric = {
        "comparison": comparison,
        "deltas": deltas,
        "component_mc_se": {"sinekan_control": baseline_se, "mlp_replacement": mlp_se},
        "initialization_summary": protocol["initialization_summary"],
    }
    (output / "numeric-summary.json").write_text(json.dumps(numeric, indent=2) + "\n")
    with (output / "numeric-summary.csv").open("w", newline="") as handle:
        fields = (
            "arm",
            "last_10_training_energy_per_site",
            "fresh_total_energy_per_site",
            "fresh_total_energy_mc_se",
            "fresh_diagonal_energy_per_site",
            "fresh_off_diagonal_energy_per_site",
            "exact_neel_fraction",
            "unique_fraction",
            "mean_conditional_entropy_nats",
            "mean_max_conditional_probability",
            "mean_connected_ratio_magnitude",
            "mean_connected_phase_cosine",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for arm, values in comparison.items():
            writer.writerow(
                {
                    "arm": arm,
                    "last_10_training_energy_per_site": values[
                        "last_10_training_energy_per_site"
                    ],
                    "fresh_total_energy_per_site": values[
                        "total_energy_per_site_mean"
                    ],
                    "fresh_total_energy_mc_se": values[
                        "total_energy_per_site_mc_se"
                    ],
                    "fresh_diagonal_energy_per_site": values[
                        "diagonal_energy_per_site_mean"
                    ],
                    "fresh_off_diagonal_energy_per_site": values[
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

    (output / "analysis-report.md").write_text(
        f"""# Parameter-matched MLP versus SineKAN SineGRU

## Answer

Under the locked seed-101 protocol, replacing only the five SineKAN transforms
with parameter-matched MLPs produced the fresh results below.

| Arm | Last-10 train E/N | Fresh E/N +/- MC SE | Diagonal E/N | Off-diagonal E/N | Exact Neel | Unique | Connected ratio | Phase cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SineKAN control | {base['last_10_training_energy_per_site']:.8f} | {base['total_energy_per_site_mean']:.8f} +/- {base['total_energy_per_site_mc_se']:.8f} | {base['diagonal_energy_per_site_mean']:.8f} | {base['off_diagonal_energy_per_site_mean']:.8f} | {base['exact_neel_fraction']:.4f} | {base['unique_fraction']:.4f} | {base['mean_connected_ratio_magnitude']:.6g} | {base['mean_connected_phase_cosine']:.6f} |
| Matched MLP | {mlp['last_10_training_energy_per_site']:.8f} | {mlp['total_energy_per_site_mean']:.8f} +/- {mlp['total_energy_per_site_mc_se']:.8f} | {mlp['diagonal_energy_per_site_mean']:.8f} | {mlp['off_diagonal_energy_per_site_mean']:.8f} | {mlp['exact_neel_fraction']:.4f} | {mlp['unique_fraction']:.4f} | {mlp['mean_connected_ratio_magnitude']:.6g} | {mlp['mean_connected_phase_cosine']:.6f} |

## Exact differences

- Fresh total-energy delta (MLP minus SineKAN): {deltas['fresh_total_energy_mlp_minus_sinekan']:+.8f} E/N.
- Fresh diagonal-energy delta: {deltas['fresh_diagonal_energy_mlp_minus_sinekan']:+.8f} E/N.
- Fresh off-diagonal-energy delta: {deltas['fresh_off_diagonal_energy_mlp_minus_sinekan']:+.8f} E/N.
- Exact-Neel fraction delta: {deltas['exact_neel_fraction_mlp_minus_sinekan']:+.4f}.
- Unique-sample fraction delta: {deltas['unique_fraction_mlp_minus_sinekan']:+.4f}.

## Initialization contract

All {protocol['initialization_summary']['shared_tensor_groups']} shared tensor
groups are bitwise paired. Every MLP and SineKAN branch has exactly 296
trainables. On the locked fixed branch-input probe, initial MLP output RMS is
{protocol['initialization_summary']['mlp_output_rms']:.6f} versus
{protocol['initialization_summary']['sinekan_output_rms']:.6f} for SineKAN; no
rescaling or tuning was applied.

## Claim candidate

- Claim: Under this one-seed finite-budget protocol, the parameter-matched MLP
  replacement changed the energy and support diagnostics by the exact values
  above.
  - Source evidence: two complete 500-step trajectories and independent
    2,000-sample full-Hamiltonian checkpoint evaluations.
  - Allowed wording: descriptive seed-101 comparison of the branch basis family.
  - Forbidden stronger wording: statistically significant superiority,
    seed-robust avoidance of collapse, or proof that SineKAN alone causes it.
  - Uncertainty: one independent training seed; MLP and SineKAN initial branch
    output RMS differ despite exact trainable-parameter and shared-tensor pairing.
  - Next check: paired multi-seed replication of the decision-changing outcome.
  - Decision: keep as a controlled one-seed architecture diagnostic.

## Evidence boundary

The 2,000 evaluation samples quantify fixed-checkpoint Monte Carlo uncertainty,
not training-seed uncertainty. Training rows are correlated optimizer states.
No p-value or between-seed confidence interval is valid.
"""
    )
    (output / "stats-appendix.md").write_text(
        f"""# Statistics appendix

- Independent training seeds per arm: 1.
- Training updates per arm: {protocol['steps']} correlated optimizer states.
- Samples per update: {protocol['samples_per_step']}.
- Fresh samples per fixed checkpoint: {protocol['evaluation_samples']}.
- Fresh error bars: sample-level Monte Carlo SE, not seed uncertainty.
- Inferential tests: none; one seed cannot support a between-model p-value.
- Effect reporting: exact descriptive energy-component and support deltas.
- Initialization caveat: trainables and shared tensors match exactly, but branch
  output distributions are not artificially rescaled.
"""
    )
    (output / "figure-catalog.md").write_text(
        f"""# Figure catalog

## Figure 1: Full-Heisenberg training comparison

- Files: `figures/figure-01-energy-training-comparison.pdf`, `.svg`, `.png`.
- Purpose: compare the complete finite-budget energy trajectories.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: last-10 E/N is {base['last_10_training_energy_per_site']:.6f} for SineKAN and {mlp['last_10_training_energy_per_site']:.6f} for MLP.
- Interpretation: shows the branch-family trajectory change under matched surrounding workflow.
- Implication: identifies whether the MLP arm warrants multi-seed replication.

## Figure 2: MLP energy components

- Files: `figures/figure-02-mlp-energy-components.pdf`, `.svg`, `.png`.
- Purpose: separate diagonal and off-diagonal contributions during MLP training.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: fresh MLP Ediag/N={mlp['diagonal_energy_per_site_mean']:.6f}, Eoff/N={mlp['off_diagonal_energy_per_site_mean']:.6f}.
- Interpretation: reveals whether a low total comes from the classical diagonal shortcut or connected quantum energy.
- Implication: blocks an energy-only architecture claim.

## Figure 3: Fresh energy decomposition

- Files: `figures/figure-03-fresh-energy-components.pdf`, `.svg`, `.png`.
- Purpose: compare total, diagonal, and off-diagonal checkpoint energies.
- Error bars: sample-level Monte Carlo SE for each fixed checkpoint/component.
- Observation: fresh total delta is {deltas['fresh_total_energy_mlp_minus_sinekan']:+.6f} E/N.
- Interpretation: distinguishes the physical source of any branch-family difference.
- Implication: determines whether the result changes the support-collapse hypothesis.

## Figure 4: Support and connected physics

- Files: `figures/figure-04-support-and-connected-physics.pdf`, `.svg`, `.png`.
- Purpose: compare Neel concentration, support, amplitude ratios, and phase alignment.
- Data: 2,000 fresh samples per fixed checkpoint.
- Observation: exact-Neel delta={deltas['exact_neel_fraction_mlp_minus_sinekan']:+.4f}; unique delta={deltas['unique_fraction_mlp_minus_sinekan']:+.4f}.
- Interpretation: tests whether MLP changes the collapse mechanism rather than only noisy energy rows.
- Implication: gates any claim that SineKAN is uniquely responsible.

## Figure 5: Support-concentration proxy

- Files: `figures/figure-05-support-concentration-proxy.pdf`, `.svg`, `.png`.
- Purpose: compare sampled whole-configuration log probability during training.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: this is a trajectory proxy, not exact Shannon entropy.
- Interpretation: shows how quickly each model concentrates its autoregressive distribution.
- Implication: helps distinguish delayed collapse from sustained support.
"""
    )
    audit = {
        "matched_protocol_fields": list(COMMON_FIELDS),
        "protocol_mismatches": mismatches,
        "trainable_parameter_count_matched": True,
        "shared_tensor_groups_bitwise_paired": protocol[
            "initialization_summary"
        ]["shared_tensor_groups"],
        "chunking": protocol["chunking"],
        "fallback": protocol["fallback"],
        "gradient_clip": protocol["gradient_clip"],
        "probability_clipping": protocol["probability_clipping"],
        "training_rows_per_arm": int(protocol["steps"]),
        "fresh_evaluation_samples_per_arm": int(protocol["evaluation_samples"]),
        "inferential_statistics_performed": False,
    }
    (output / "protocol-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(numeric, indent=2))


if __name__ == "__main__":
    main()
