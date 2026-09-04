"""Create the strict one-seed analysis bundle for the L=8 comparison."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root",
        type=Path,
        default=ROOT / "results/l8_1000_comparison/20260812_seed991",
    )
    return parser.parse_args()


def save_figure(figure, figures, stem):
    figure.savefig(figures / f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(figures / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def main():
    args = parse_args()
    baseline_dir = args.run_root / "baseline"
    pinn_dir = args.run_root / "pinn"
    analysis_dir = args.run_root / "analysis-output"
    figures_dir = analysis_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    baseline_result = json.loads((baseline_dir / "all_evaluations.json").read_text())[0]
    pinn_result = json.loads((pinn_dir / "result.json").read_text())
    baseline_curve = read_csv(baseline_dir / "baseline_seed991_training.csv")
    pinn_curve = read_csv(pinn_dir / "training.csv")
    pinn_g0 = next(row for row in pinn_result["evaluation"] if row["coupling"] == 0.0)
    pinn_g05 = next(row for row in pinn_result["evaluation"] if row["coupling"] == 0.5)

    baseline_energy = baseline_result["energy_per_site"]
    baseline_se = baseline_result["energy_stderr_per_site"]
    pinn_energy = pinn_g0["energy_per_site"]
    pinn_se = pinn_g0["energy_stderr_per_site"]
    delta = pinn_energy - baseline_energy
    delta_se = math.sqrt(baseline_se**2 + pinn_se**2)
    delta_ci = (delta - 1.96 * delta_se, delta + 1.96 * delta_se)
    relative_delta = 100.0 * delta / abs(baseline_energy)

    comparison_rows = [
        {
            "method": "parityAffect baseline",
            "coupling": 0.0,
            "evaluation_samples": baseline_result["samples"],
            "parameters": baseline_result["parameters"],
            "energy_per_site": baseline_energy,
            "mc_stderr_per_site": baseline_se,
            "real_energy_std_per_site": baseline_result["energy_std_per_site"],
            "complex_variance_per_site": "not_recorded",
        },
        {
            "method": "PyTorch PINN",
            "coupling": 0.0,
            "evaluation_samples": pinn_g0["samples"],
            "parameters": pinn_result["parameters"],
            "energy_per_site": pinn_energy,
            "mc_stderr_per_site": pinn_se,
            "real_energy_std_per_site": pinn_g0[
                "energy_standard_deviation_per_site"
            ],
            "complex_variance_per_site": pinn_g0["complex_variance_per_site"],
        },
        {
            "method": "PyTorch PINN",
            "coupling": 0.5,
            "evaluation_samples": pinn_g05["samples"],
            "parameters": pinn_result["parameters"],
            "energy_per_site": pinn_g05["energy_per_site"],
            "mc_stderr_per_site": pinn_g05["energy_stderr_per_site"],
            "real_energy_std_per_site": pinn_g05[
                "energy_standard_deviation_per_site"
            ],
            "complex_variance_per_site": pinn_g05["complex_variance_per_site"],
        },
    ]
    write_csv(analysis_dir / "exact-summary.csv", comparison_rows)

    baseline_steps = np.asarray([int(row["step"]) for row in baseline_curve])
    baseline_training_energy = np.asarray(
        [float(row["energy_per_site"]) for row in baseline_curve]
    )
    pinn_steps = np.asarray([int(row["step"]) for row in pinn_curve])
    pinn_training_g0 = np.asarray(
        [float(row["energy_g0p0_per_site"]) for row in pinn_curve]
    )
    pinn_training_g05 = np.asarray(
        [float(row["energy_g0p5_per_site"]) for row in pinn_curve]
    )
    initial_variance_residual = float(pinn_curve[0]["mean_variance_per_site"])
    final_variance_residual = float(pinn_curve[-1]["mean_variance_per_site"])
    initial_gradient_residual = float(
        pinn_curve[0]["mean_gradient_residual_per_site"]
    )
    final_gradient_residual = float(
        pinn_curve[-1]["mean_gradient_residual_per_site"]
    )

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "lines.linewidth": 1.6,
        }
    )
    figure, axis = plt.subplots(figsize=(7.0, 3.7))
    axis.plot(
        baseline_steps,
        baseline_training_energy,
        color="#0072B2",
        label="parityAffect, g=0",
    )
    axis.plot(
        pinn_steps,
        pinn_training_g0,
        color="#D55E00",
        label="PINN, g=0",
    )
    axis.plot(
        pinn_steps,
        pinn_training_g05,
        color="#009E73",
        linestyle="--",
        label="PINN, g=0.5 (different Hamiltonian)",
    )
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("Sampled training energy per site")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    save_figure(figure, figures_dir, "figure-01-training-energy")

    figure, axis = plt.subplots(figsize=(7.0, 3.7))
    axis.plot(
        pinn_steps,
        [float(row["mean_variance_per_site"]) for row in pinn_curve],
        color="#E69F00",
        label="Stationary variance residual",
    )
    axis.plot(
        pinn_steps,
        [float(row["mean_gradient_residual_per_site"]) for row in pinn_curve],
        color="#CC79A7",
        linestyle="--",
        label="Coupling-gradient residual",
    )
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("Residual per site")
    axis.set_yscale("log")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    save_figure(figure, figures_dir, "figure-02-pinn-residuals")

    figure, axis = plt.subplots(figsize=(4.0, 3.7))
    labels = ["parityAffect\ng=0", "PINN\ng=0"]
    energies = [baseline_energy, pinn_energy]
    errors = [baseline_se, pinn_se]
    colors = ["#0072B2", "#D55E00"]
    for index, (energy, error, color) in enumerate(zip(energies, errors, colors)):
        axis.errorbar(
            [index],
            [energy],
            yerr=[error],
            fmt="o",
            markersize=7,
            capsize=4,
            color=color,
        )
        offset = (10, 10) if index == 0 else (-10, -10)
        axis.annotate(
            f"{energy:.4f}\nSE {error:.4f}",
            xy=(index, energy),
            xytext=offset,
            textcoords="offset points",
            ha="left" if index == 0 else "right",
            va="bottom" if index == 0 else "top",
            fontsize=8,
        )
    axis.set_xticks([0, 1], labels)
    axis.set_ylim(min(energies) - 0.02, max(energies) + 0.02)
    axis.set_ylabel("Final energy per site (lower is better)")
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, figures_dir, "figure-03-final-g0-comparison")

    analysis_summary = {
        "primary_metric": "final 10000-sample energy per site at g=0",
        "lower_is_better": True,
        "seed_count_per_method": 1,
        "seed": 991,
        "baseline_energy_per_site": baseline_energy,
        "baseline_mc_stderr_per_site": baseline_se,
        "pinn_g0_energy_per_site": pinn_energy,
        "pinn_g0_mc_stderr_per_site": pinn_se,
        "baseline_real_energy_std_per_site": baseline_result[
            "energy_std_per_site"
        ],
        "pinn_g0_real_energy_std_per_site": pinn_g0[
            "energy_standard_deviation_per_site"
        ],
        "pinn_minus_baseline_energy_per_site": delta,
        "pinn_minus_baseline_mc_95ci": list(delta_ci),
        "relative_energy_delta_percent": relative_delta,
        "seed_level_inference": "blocked: one trained seed per method",
        "pinn_g05_energy_per_site": pinn_g05["energy_per_site"],
        "baseline_parameters": baseline_result["parameters"],
        "pinn_parameters": pinn_result["parameters"],
        "baseline_stage_seconds": baseline_result["stage_seconds"],
        "pinn_wall_seconds": pinn_result["wall_seconds"],
        "pinn_training_resources": pinn_result["training_resources"],
        "baseline_probability_parameterization": "clipped_softmax",
        "baseline_phase_parameterization": "pi_times_softsign",
        "pinn_probability_parameterization": "log_softmax",
        "pinn_phase_parameterization": "linear_phase_head",
        "shared_seed991_rnn_and_head_tensors_exactly_equal": True,
        "tensorflow_fixed_loss_and_18_gradients_match": True,
        "pinn_initial_variance_residual_per_site": initial_variance_residual,
        "pinn_final_variance_residual_per_site": final_variance_residual,
        "pinn_variance_residual_final_over_initial": final_variance_residual
        / initial_variance_residual,
        "pinn_initial_gradient_residual_per_site": initial_gradient_residual,
        "pinn_final_gradient_residual_per_site": final_gradient_residual,
        "pinn_gradient_residual_final_over_initial": final_gradient_residual
        / initial_gradient_residual,
    }
    with (analysis_dir / "comparison.json").open("w") as handle:
        json.dump(analysis_summary, handle, indent=2)

    direction = "degraded" if delta > 0.0 else "improved"
    general_verb = "degrades" if delta > 0.0 else "improves"
    allowed = (
        f"At seed 991 and the fixed 1000-step budget, the PINN g=0 evaluation "
        f"{direction} by {abs(delta):.8f} energy/site relative to parityAffect."
    )
    report = f"""# L=8 parityAffect versus coupling-conditioned PINN

## Analysis question

Does the coupling-conditioned PINN improve or degrade the unchanged
`parityAffect` state at the directly comparable `g=0` Hamiltonian after 1000
optimizer steps and a 10,000-sample final evaluation?

## Primary result

| Method | g | Parameters | Evaluation samples | Energy/site | Monte Carlo SE |
|---|---:|---:|---:|---:|---:|
| parityAffect baseline | 0.0 | {baseline_result['parameters']} | {baseline_result['samples']} | {baseline_energy:.10f} | {baseline_se:.10f} |
| PyTorch PINN | 0.0 | {pinn_result['parameters']} | {pinn_g0['samples']} | {pinn_energy:.10f} | {pinn_se:.10f} |
| PyTorch PINN | 0.5 | {pinn_result['parameters']} | {pinn_g05['samples']} | {pinn_g05['energy_per_site']:.10f} | {pinn_g05['energy_stderr_per_site']:.10f} |

The directly comparable difference is `PINN(g=0) - baseline = {delta:.10f}`
energy/site ({relative_delta:+.4f}% relative to the magnitude of the baseline).
The normal-approximation interval from final Monte Carlo sampling error alone is
`[{delta_ci[0]:.10f}, {delta_ci[1]:.10f}]`. This interval does **not** include
training-seed uncertainty.

The real local-energy standard deviation per site was
`{baseline_result['energy_std_per_site']:.10f}` for parityAffect and
`{pinn_g0['energy_standard_deviation_per_site']:.10f}` for PINN `g=0`, so the
PINN state also retained a broader real local-energy distribution.

## PINN residual dynamics

- Stationary variance residual/site: `{initial_variance_residual:.8f}` at step 1
  to `{final_variance_residual:.8f}` at step 1000
  (`{final_variance_residual / initial_variance_residual:.2f}x`).
- Coupling-gradient residual/site: `{initial_gradient_residual:.8f}` at step 1
  to `{final_gradient_residual:.8f}` at step 1000
  (`{final_gradient_residual / initial_gradient_residual:.2f}x`).

Both residuals fell from their mid-run peaks but ended well above initialization.
At the chosen weights and 1000-step budget, the auxiliary terms therefore did
not drive their raw diagnostics below the initial state.

## Evidence boundary

- The unit for method-level inference is a trained seed, and there is only one
  seed per method. A p-value, seed-level confidence interval, and standardized
  effect size are therefore invalid and are not reported.
- The 10,000 local-energy samples estimate uncertainty conditional on each
  trained state; they are not 10,000 independent training replications.
- Only PINN `g=0` is Hamiltonian-matched to parityAffect. PINN `g=0.5` is
  reported for stability/coverage, not as a baseline contrast.
- This is an end-to-end comparison: the PINN has {pinn_result['parameters'] - baseline_result['parameters']}
  additional coupling-adapter parameters and sees 50 samples per coupling per
  update, whereas parityAffect sees 100 `g=0` samples.
- The nine shared seed-991 MD-RNN, amplitude-head, and phase-head tensors were
  verified byte-for-byte equal before training.
- The control retains clipped-softmax probabilities and a bounded
  `pi * softsign(phase_head)` output; the PINN uses exact log-softmax
  probabilities and a linear phase head. The outcome therefore cannot be
  attributed to the auxiliary losses alone.

## Claim candidates

- Claim:
  - Source evidence: final 10,000-sample evaluations at seed 991.
  - Allowed wording: {allowed}
  - Forbidden stronger wording: "PINN generally {general_verb} parityAffect" or
    any significance/generalization claim.
  - Uncertainty: Monte Carlo SE is quantified; across-seed uncertainty is unknown.
  - Next check: repeat the matched protocol for at least 5 seeds and add an
    energy-only conditioned ablation with the same architecture/sample split,
    plus a parityAffect-compatible bounded-phase ablation.
  - Decision: keep as a finite-budget observation.

## What changed in the experimental understanding

The PyTorch reorganization established that the complete variance-plus-response
PINN objective is computationally feasible at `L=8`, where the TensorFlow graph
could not finish one step. A deterministic fixed-batch validation matched the
TensorFlow loss, condition metrics, and all 18 parameter-gradient tensors within
float32 tolerance. The numeric result above determines whether this end-to-end
PINN version helps at the fixed budget; attribution to the auxiliary physics
terms remains blocked without the energy-only conditioned ablation.
"""
    (analysis_dir / "analysis-report.md").write_text(report)

    stats_appendix = f"""# Statistical appendix

## Design and unit of analysis

- Methods: unchanged parityAffect baseline and coupling-conditioned PyTorch PINN.
- Primary metric: final energy/site at `g=0`; lower is better.
- Training replications: one seed (991) per method.
- Evaluation sampling: 10,000 autoregressive configurations per reported condition.

## Valid descriptive quantities

- Baseline: `{baseline_energy:.10f} ± {baseline_se:.10f}` Monte Carlo SE.
- PINN g=0: `{pinn_energy:.10f} ± {pinn_se:.10f}` Monte Carlo SE.
- Difference: `{delta:.10f}` energy/site.
- Sampling-only normal interval for difference: `[{delta_ci[0]:.10f}, {delta_ci[1]:.10f}]`.

## Inferential blocker

Normality tests, paired tests, p-values, and seed-level effect sizes are not
defined for one trained seed per method. Training-curve steps are correlated
optimization states and are not treated as independent replications. Evaluation
samples quantify local-energy Monte Carlo error conditional on one trained
wavefunction; they do not repair the missing seed replication.

## Multiple comparisons

There is one predeclared direct contrast, PINN `g=0` versus baseline `g=0`, so
no multiplicity correction is applicable. PINN `g=0.5` is descriptive only.
"""
    (analysis_dir / "stats-appendix.md").write_text(stats_appendix)

    figure_catalog = """# Figure catalog

## figure-01-training-energy.pdf

- Purpose: compare finite-budget optimization trajectories and show both PINN conditions.
- Data source: the two 1000-step training CSV files.
- Caption requirements: sampled energy/site, one seed, no smoothing or error ribbon; g=0.5 uses a different Hamiltonian.
- Key observation: compare endpoint and trajectory shape, not individual noisy steps.
- Interpretation: shows optimization behavior but cannot establish seed-level robustness.

## figure-02-pinn-residuals.pdf

- Purpose: determine whether both PINN residual metrics remain finite and decrease during training.
- Data source: PINN training.csv.
- Caption requirements: log y-axis, per-site residuals, weights are not applied to plotted values.
- Key observation: inspect stationary variance and coupling-gradient residual trends together.
- Interpretation: both metrics remain finite and fall from mid-run peaks, but end roughly nine times above step 1; this is a stability diagnostic, not an energy-causality claim.

## figure-03-final-g0-comparison.pdf

- Purpose: display the directly comparable final g=0 energy estimates.
- Data source: 10,000-sample final evaluations.
- Caption requirements: points are one trained seed; bars are Monte Carlo SE conditional on that state; the energy axis is zoomed and does not include zero.
- Key observation: lower energy is better and the vertical separation is the primary numeric contrast.
- Interpretation: establishes the seed-991 finite-budget outcome only.
"""
    (analysis_dir / "figure-catalog.md").write_text(figure_catalog)

    launched_manifest = json.loads(
        (args.run_root / "launched-source-manifest.json").read_text()
    )
    analysis_files = [ROOT / "analyze_comparison.py"]
    manifest = {
        "executed_source": launched_manifest,
        "analysis_source": [
            {"path": str(path), "sha256": sha256(path)} for path in analysis_files
        ],
    }
    with (analysis_dir / "source-manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"ANALYSIS_DONE output={analysis_dir}", flush=True)


if __name__ == "__main__":
    main()
