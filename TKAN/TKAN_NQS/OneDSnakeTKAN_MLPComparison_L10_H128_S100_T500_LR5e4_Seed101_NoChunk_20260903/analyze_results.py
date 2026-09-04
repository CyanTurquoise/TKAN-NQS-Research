"""Analyze the native-KAN versus parameter-matched MLP TKAN_NQS runs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KAN_ARM = "native_kan"
MLP_ARM = "matched_mlp"
ARMS = (KAN_ARM, MLP_ARM)
FIELDS = (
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
MATCHED_PROTOCOL_FIELDS = (
    "lattice_size",
    "num_spins",
    "boundary_condition",
    "hamiltonian",
    "j",
    "num_bonds",
    "units",
    "sub_kan_input_dim",
    "sub_kan_output_dim",
    "tkan_branches",
    "samples_per_step",
    "steps",
    "learning_rate",
    "learning_rate_schedule",
    "optimizer",
    "training_diagonal_weight",
    "training_off_diagonal_weight",
    "gradient_clip",
    "probability_clipping",
    "chunking",
    "fallback",
    "seed",
    "use_complex",
    "apply_marshall_sign",
    "h_symmetries_u1",
    "l_symmetries_c4v",
    "spin_parity",
    "local_energy_batching",
    "evaluation_samples",
    "evaluation_seed",
    "evaluation_batching",
    "parameter_count",
)
LABELS = {KAN_ARM: "Native KAN", MLP_ARM: "Matched MLP"}
COLORS = {KAN_ARM: "#0072B2", MLP_ARM: "#D55E00"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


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


def validate_rows(rows, steps):
    observed = np.asarray([row["step"] for row in rows], np.int64)
    if not np.array_equal(observed, np.arange(1, steps + 1)):
        raise RuntimeError("incomplete training sequence")
    values = np.asarray([[row[field] for field in FIELDS[1:]] for row in rows])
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
    data = {}
    for arm in ARMS:
        run_dir = args.run_root / arm
        protocol = json.loads((run_dir / "protocol.json").read_text())
        result = json.loads((run_dir / "result.json").read_text())
        evaluation = json.loads((run_dir / "evaluation/summary.json").read_text())
        initialization = json.loads((run_dir / "initialization.json").read_text())
        rows = read_rows(run_dir / "training.csv")
        validate_rows(rows, int(protocol["steps"]))
        if protocol["arm"] != arm or result["arm"] != arm or evaluation["arm"] != arm:
            raise RuntimeError(f"arm mismatch for {arm}")
        if not initialization["all_shared_tensors_bitwise_equal"]:
            raise RuntimeError("shared initialization mismatch")
        data[arm] = {
            "run_dir": run_dir,
            "protocol": protocol,
            "result": result,
            "evaluation": evaluation,
            "initialization": initialization,
            "rows": rows,
        }

    reference_protocol = data[KAN_ARM]["protocol"]
    mismatches = {}
    for field in MATCHED_PROTOCOL_FIELDS:
        values = [data[arm]["protocol"][field] for arm in ARMS]
        if values[0] != values[1]:
            mismatches[field] = values
    if mismatches:
        raise RuntimeError(f"protocol mismatch: {mismatches}")
    if data[KAN_ARM]["protocol"]["source_dependencies"] != data[MLP_ARM][
        "protocol"
    ]["source_dependencies"]:
        raise RuntimeError("source dependency hashes differ between arms")

    num_spins = int(reference_protocol["num_spins"])
    for arm in ARMS:
        data[arm]["component_se"] = component_se(
            data[arm]["run_dir"] / "evaluation/local-energy-components.npz",
            num_spins,
        )
    output = args.run_root / "analysis-output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=False)
    configure_matplotlib()

    steps = np.asarray([row["step"] for row in data[KAN_ARM]["rows"]])
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    for arm in ARMS:
        energy = np.asarray(
            [row["energy_per_site"] for row in data[arm]["rows"]]
        )
        ax.plot(
            steps[9:],
            moving_mean(energy),
            color=COLORS[arm],
            linewidth=1.8,
            label=LABELS[arm],
        )
    ax.axhline(-0.5, color="black", linestyle="--", linewidth=1.0, label="Classical Neel -0.5")
    ax.set_xlabel("Training step (10-step moving mean ends at step)")
    ax.set_ylabel("Full-Heisenberg energy per site")
    ax.set_xlim(10, int(reference_protocol["steps"]))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-01-energy-training-comparison")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), constrained_layout=True, sharey=True)
    for ax, arm in zip(axes, ARMS):
        rows = data[arm]["rows"]
        total = np.asarray([row["energy_per_site"] for row in rows])
        diagonal = np.asarray([row["diagonal_energy_per_site"] for row in rows])
        off_diagonal = np.asarray(
            [row["off_diagonal_energy_per_site"] for row in rows]
        )
        ax.plot(steps[9:], moving_mean(total), color="black", linewidth=1.5, label="Total")
        ax.plot(steps[9:], moving_mean(diagonal), color="#0072B2", linewidth=1.5, label="Diagonal")
        ax.plot(steps[9:], moving_mean(off_diagonal), color="#D55E00", linewidth=1.5, label="Off-diagonal")
        ax.set_title(LABELS[arm])
        ax.set_xlabel("Training step")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Energy contribution per site")
    axes[1].legend(loc="best")
    save_figure(fig, figures / "figure-02-component-trajectories")

    component_keys = ("total", "diagonal", "off_diagonal")
    component_labels = ("Total", "Diagonal", "Off-diagonal")
    x = np.arange(3)
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    for offset, arm in zip((-width / 2, width / 2), ARMS):
        evaluation = data[arm]["evaluation"]
        values = [
            evaluation["total_energy_per_site_mean"],
            evaluation["diagonal_energy_per_site_mean"],
            evaluation["off_diagonal_energy_per_site_mean"],
        ]
        ax.bar(
            x + offset,
            values,
            width,
            yerr=[data[arm]["component_se"][key] for key in component_keys],
            capsize=3,
            color=COLORS[arm],
            label=LABELS[arm],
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
    labels = [LABELS[arm] for arm in ARMS]
    for ax, metric, label in zip(axes.flat, support_metrics, support_labels):
        ax.bar(
            labels,
            [data[arm]["evaluation"][metric] for arm in ARMS],
            color=[COLORS[arm] for arm in ARMS],
        )
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=14)
        ax.grid(True, axis="y", alpha=0.25)
    save_figure(fig, figures / "figure-04-support-and-connected-physics")

    fig, ax = plt.subplots(figsize=(7.0, 3.8), constrained_layout=True)
    for arm in ARMS:
        logp = np.asarray(
            [row["mean_log_probability"] for row in data[arm]["rows"]]
        )
        ax.plot(
            steps[9:],
            moving_mean(logp),
            color=COLORS[arm],
            linewidth=1.7,
            label=LABELS[arm],
        )
    ax.set_xlabel("Training step (10-step moving mean ends at step)")
    ax.set_ylabel("Mean sampled whole-configuration log probability")
    ax.set_xlim(10, int(reference_protocol["steps"]))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_figure(fig, figures / "figure-05-support-concentration-proxy")

    with (output / "combined-training.csv").open("w", newline="") as handle:
        fields = (
            "step",
            "native_kan_energy_per_site",
            "native_kan_diagonal_energy_per_site",
            "native_kan_off_diagonal_energy_per_site",
            "native_kan_mean_log_probability",
            "matched_mlp_energy_per_site",
            "matched_mlp_diagonal_energy_per_site",
            "matched_mlp_off_diagonal_energy_per_site",
            "matched_mlp_mean_log_probability",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for kan_row, mlp_row in zip(
            data[KAN_ARM]["rows"],
            data[MLP_ARM]["rows"],
        ):
            writer.writerow(
                {
                    "step": kan_row["step"],
                    "native_kan_energy_per_site": kan_row["energy_per_site"],
                    "native_kan_diagonal_energy_per_site": kan_row[
                        "diagonal_energy_per_site"
                    ],
                    "native_kan_off_diagonal_energy_per_site": kan_row[
                        "off_diagonal_energy_per_site"
                    ],
                    "native_kan_mean_log_probability": kan_row[
                        "mean_log_probability"
                    ],
                    "matched_mlp_energy_per_site": mlp_row["energy_per_site"],
                    "matched_mlp_diagonal_energy_per_site": mlp_row[
                        "diagonal_energy_per_site"
                    ],
                    "matched_mlp_off_diagonal_energy_per_site": mlp_row[
                        "off_diagonal_energy_per_site"
                    ],
                    "matched_mlp_mean_log_probability": mlp_row[
                        "mean_log_probability"
                    ],
                }
            )

    comparison = {}
    for arm in ARMS:
        result = data[arm]["result"]
        evaluation = data[arm]["evaluation"]
        comparison[arm] = {
            "label": LABELS[arm],
            "last_10_training_energy_per_site": result[
                "last_10_mean_energy_per_site"
            ],
            "first_energy_per_site": result["first_energy_per_site"],
            **{
                key: evaluation[key]
                for key in (
                    "total_energy_per_site_mean",
                    "total_energy_per_site_mc_se",
                    "diagonal_energy_per_site_mean",
                    "off_diagonal_energy_per_site_mean",
                    "exact_neel_fraction",
                    "unique_fraction",
                    "largest_configuration_fraction",
                    "collision_effective_support",
                    "mean_conditional_entropy_nats",
                    "mean_max_conditional_probability",
                    "mean_connected_ratio_magnitude",
                    "median_connected_ratio_magnitude",
                    "mean_connected_phase_cosine",
                )
            },
        }
    kan = comparison[KAN_ARM]
    mlp = comparison[MLP_ARM]
    deltas = {
        "fresh_total_energy_mlp_minus_kan": mlp["total_energy_per_site_mean"]
        - kan["total_energy_per_site_mean"],
        "fresh_diagonal_energy_mlp_minus_kan": mlp[
            "diagonal_energy_per_site_mean"
        ]
        - kan["diagonal_energy_per_site_mean"],
        "fresh_off_diagonal_energy_mlp_minus_kan": mlp[
            "off_diagonal_energy_per_site_mean"
        ]
        - kan["off_diagonal_energy_per_site_mean"],
        "exact_neel_fraction_mlp_minus_kan": mlp["exact_neel_fraction"]
        - kan["exact_neel_fraction"],
        "unique_fraction_mlp_minus_kan": mlp["unique_fraction"]
        - kan["unique_fraction"],
    }
    numeric = {
        "comparison": comparison,
        "deltas": deltas,
        "component_mc_se": {
            arm: data[arm]["component_se"] for arm in ARMS
        },
        "initialization_summary": reference_protocol["initialization_summary"],
    }
    (output / "numeric-summary.json").write_text(
        json.dumps(numeric, indent=2) + "\n"
    )
    with (output / "numeric-summary.csv").open("w", newline="") as handle:
        fields = (
            "arm",
            "first_energy_per_site",
            "last_10_training_energy_per_site",
            "fresh_total_energy_per_site",
            "fresh_total_energy_mc_se",
            "fresh_diagonal_energy_per_site",
            "fresh_off_diagonal_energy_per_site",
            "exact_neel_fraction",
            "unique_fraction",
            "largest_configuration_fraction",
            "collision_effective_support",
            "mean_conditional_entropy_nats",
            "mean_max_conditional_probability",
            "mean_connected_ratio_magnitude",
            "median_connected_ratio_magnitude",
            "mean_connected_phase_cosine",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for arm, values in comparison.items():
            writer.writerow(
                {
                    "arm": arm,
                    "first_energy_per_site": values["first_energy_per_site"],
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
                    "largest_configuration_fraction": values[
                        "largest_configuration_fraction"
                    ],
                    "collision_effective_support": values[
                        "collision_effective_support"
                    ],
                    "mean_conditional_entropy_nats": values[
                        "mean_conditional_entropy_nats"
                    ],
                    "mean_max_conditional_probability": values[
                        "mean_max_conditional_probability"
                    ],
                    "mean_connected_ratio_magnitude": values[
                        "mean_connected_ratio_magnitude"
                    ],
                    "median_connected_ratio_magnitude": values[
                        "median_connected_ratio_magnitude"
                    ],
                    "mean_connected_phase_cosine": values[
                        "mean_connected_phase_cosine"
                    ],
                }
            )

    (output / "analysis-report.md").write_text(
        f"""# One-branch TKAN_NQS: native KAN versus matched MLP

## Answer

Under the locked seed-101 full-Heisenberg protocol, the exactly parameter-
matched branch replacement produced the fresh results below.

| Arm | Last-10 train E/N | Fresh E/N +/- MC SE | Diagonal E/N | Off-diagonal E/N | Exact Neel | Unique | Connected ratio | Phase cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native KAN | {kan['last_10_training_energy_per_site']:.8f} | {kan['total_energy_per_site_mean']:.8f} +/- {kan['total_energy_per_site_mc_se']:.8f} | {kan['diagonal_energy_per_site_mean']:.8f} | {kan['off_diagonal_energy_per_site_mean']:.8f} | {kan['exact_neel_fraction']:.4f} | {kan['unique_fraction']:.4f} | {kan['mean_connected_ratio_magnitude']:.6g} | {kan['mean_connected_phase_cosine']:.6f} |
| Matched MLP | {mlp['last_10_training_energy_per_site']:.8f} | {mlp['total_energy_per_site_mean']:.8f} +/- {mlp['total_energy_per_site_mc_se']:.8f} | {mlp['diagonal_energy_per_site_mean']:.8f} | {mlp['off_diagonal_energy_per_site_mean']:.8f} | {mlp['exact_neel_fraction']:.4f} | {mlp['unique_fraction']:.4f} | {mlp['mean_connected_ratio_magnitude']:.6g} | {mlp['mean_connected_phase_cosine']:.6f} |

## Exact differences

- Fresh total-energy delta (MLP minus KAN): {deltas['fresh_total_energy_mlp_minus_kan']:+.8f} E/N.
- Fresh diagonal-energy delta: {deltas['fresh_diagonal_energy_mlp_minus_kan']:+.8f} E/N.
- Fresh off-diagonal-energy delta: {deltas['fresh_off_diagonal_energy_mlp_minus_kan']:+.8f} E/N.
- Exact-Neel fraction delta: {deltas['exact_neel_fraction_mlp_minus_kan']:+.4f}.
- Unique-sample fraction delta: {deltas['unique_fraction_mlp_minus_kan']:+.4f}.

## Initialization contract

All {reference_protocol['initialization_summary']['shared_tensor_groups']} shared
tensor groups are bitwise paired, and both nonlinear branches have exactly 34
trainables. On the fixed branch-input probe, initial MLP output RMS is
{reference_protocol['initialization_summary']['mlp_output_rms']:.6f} versus
{reference_protocol['initialization_summary']['kan_output_rms']:.6f} for KAN;
no rescaling or tuning was applied.

## Claim candidate

- Claim: Under this one-seed finite-budget protocol, changing only the nonlinear
  branch family produced the exact energy/support differences above.
  - Source evidence: two complete 500-step trajectories and independent
    2,000-sample full-Hamiltonian checkpoint evaluations.
  - Allowed wording: descriptive seed-101 KAN-versus-MLP branch comparison.
  - Forbidden stronger wording: statistically significant superiority,
    seed-robust behavior, or a general conclusion about KAN versus MLP.
  - Uncertainty: one independent seed and unmatched initial branch-output RMS.
  - Next check: replicate both paired arms across training seeds.
  - Decision: keep as a controlled one-seed architecture diagnostic.

## Evidence boundary

The 2,000 samples quantify fixed-checkpoint Monte Carlo uncertainty, not
training-seed uncertainty. The 500 rows are correlated optimizer states, so no
p-value or between-seed confidence interval is valid.
"""
    )
    (output / "stats-appendix.md").write_text(
        f"""# Statistics appendix

- Independent training seeds per arm: 1.
- Training updates per arm: {reference_protocol['steps']} correlated states.
- Samples per update: {reference_protocol['samples_per_step']}.
- Fresh samples per checkpoint: {reference_protocol['evaluation_samples']}.
- Fresh error bars: sample-level Monte Carlo SE, not training-seed uncertainty.
- Inferential tests: none; one seed cannot support a between-branch p-value.
- Effect reporting: exact descriptive energy-component and support deltas.
- Initialization caveat: branch trainables and shared tensors match, but the
  initial branch-output RMS is recorded rather than artificially rescaled.
"""
    )
    (output / "figure-catalog.md").write_text(
        f"""# Figure catalog

## Figure 1: Full-Heisenberg training comparison

- Files: `figures/figure-01-energy-training-comparison.pdf`, `.svg`, `.png`.
- Purpose: compare complete native-KAN and matched-MLP trajectories.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: last-10 E/N is {kan['last_10_training_energy_per_site']:.6f} for KAN and {mlp['last_10_training_energy_per_site']:.6f} for MLP.
- Interpretation: shows the finite-budget effect of the branch family.
- Implication: determines whether either result warrants seed replication.

## Figure 2: Component trajectories

- Files: `figures/figure-02-component-trajectories.pdf`, `.svg`, `.png`.
- Purpose: separate diagonal and off-diagonal learning in each arm.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: fresh KAN/MLP off-diagonal E/N values are {kan['off_diagonal_energy_per_site_mean']:.6f}/{mlp['off_diagonal_energy_per_site_mean']:.6f}.
- Interpretation: distinguishes classical diagonal descent from connected physics.
- Implication: blocks total-energy-only conclusions.

## Figure 3: Fresh energy decomposition

- Files: `figures/figure-03-fresh-energy-components.pdf`, `.svg`, `.png`.
- Purpose: compare independently sampled total, diagonal, and off-diagonal energy.
- Error bars: fixed-checkpoint sample-level Monte Carlo SE.
- Observation: total MLP-minus-KAN delta={deltas['fresh_total_energy_mlp_minus_kan']:+.6f} E/N.
- Interpretation: identifies the component responsible for the difference.
- Implication: changes belief about the branch substitution mechanism.

## Figure 4: Support and connected physics

- Files: `figures/figure-04-support-and-connected-physics.pdf`, `.svg`, `.png`.
- Purpose: compare Neel concentration, support, connected ratios, and phase.
- Data: 2,000 fresh samples per fixed checkpoint.
- Observation: exact-Neel delta={deltas['exact_neel_fraction_mlp_minus_kan']:+.4f}; unique delta={deltas['unique_fraction_mlp_minus_kan']:+.4f}.
- Interpretation: distinguishes quantum support from a classical low-energy mode.
- Implication: gates claims about branch-family escape.

## Figure 5: Support-concentration proxy

- Files: `figures/figure-05-support-concentration-proxy.pdf`, `.svg`, `.png`.
- Purpose: compare sampled whole-configuration log probabilities during training.
- Data: all 500 rows; 10-step arithmetic moving means.
- Observation: plotted values are support proxies rather than exact entropy.
- Interpretation: shows when each autoregressive distribution concentrates.
- Implication: separates delayed collapse from sustained support.
"""
    )
    audit = {
        "matched_protocol_fields": list(MATCHED_PROTOCOL_FIELDS),
        "protocol_mismatches": mismatches,
        "trainable_parameters_per_arm": [
            data[arm]["result"]["parameter_count"] for arm in ARMS
        ],
        "branch_trainables_per_arm": [
            data[arm]["result"]["active_branch_trainables"] for arm in ARMS
        ],
        "shared_tensor_groups": reference_protocol["initialization_summary"][
            "shared_tensor_groups"
        ],
        "chunking": reference_protocol["chunking"],
        "fallback": reference_protocol["fallback"],
        "gradient_clip": reference_protocol["gradient_clip"],
        "probability_clipping": reference_protocol["probability_clipping"],
        "training_rows_per_arm": int(reference_protocol["steps"]),
        "fresh_evaluation_samples_per_arm": int(
            reference_protocol["evaluation_samples"]
        ),
        "inferential_statistics_performed": False,
    }
    (output / "protocol-audit.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    print(json.dumps(numeric, indent=2))


if __name__ == "__main__":
    main()
