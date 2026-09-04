"""Compare Option 05 with the approximately-60k-parameter Moss H70 run."""

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
OPTION_ROOT = (
    WORKSPACE
    / "TKAN"
    / "TKAN_NQS"
    / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
    / "results"
    / "l10_h128_s100_t200_seed101_20260820"
    / "option_05_wide_sine"
)
MOSS_ROOT = (
    WORKSPACE
    / "TKAN"
    / "TKAN_NQS"
    / "MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk"
    / "results"
    / "l10_h70_s100_t200_seed101_20260821_024306"
)
OUTPUT = PROJECT / "analysis-output"
FIGURES = OUTPUT / "figures"


def read_json(path):
    return json.loads(path.read_text())


def read_curve(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "rows": rows,
        "step": np.asarray([int(row["step"]) for row in rows], np.int64),
        "energy": np.asarray(
            [float(row["energy_per_site"]) for row in rows], np.float64
        ),
        "energy_sd": np.asarray(
            [float(row["energy_std_per_site"]) for row in rows], np.float64
        ),
        "imaginary_energy": np.asarray(
            [float(row["energy_imaginary_per_site"]) for row in rows],
            np.float64,
        ),
        "loss": np.asarray([float(row["loss"]) for row in rows], np.float64),
        "mean_log_probability": np.asarray(
            [float(row["mean_log_probability"]) for row in rows], np.float64
        ),
        "step_seconds": np.asarray(
            [float(row["step_seconds"]) for row in rows], np.float64
        ),
    }


def trailing_mean(values, window=10):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def first_threshold_step(values, threshold):
    indices = np.flatnonzero(values <= threshold)
    return None if not len(indices) else int(indices[0] + 1)


def segment(values, start, stop):
    selected = values[start - 1 : stop]
    delta = float(selected[-1] - selected[0])
    return {
        "mean": float(np.mean(selected)),
        "delta": delta,
        "slope_per_step": delta / (stop - start),
    }


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    option_protocol = read_json(OPTION_ROOT / "protocol.json")
    moss_protocol = read_json(MOSS_ROOT / "protocol.json")
    option_result = read_json(OPTION_ROOT / "result.json")
    moss_result = read_json(MOSS_ROOT / "result.json")
    option = read_curve(OPTION_ROOT / "training.csv")
    moss = read_curve(MOSS_ROOT / "training.csv")

    for label, curve in (("Option 05", option), ("Moss H70", moss)):
        if len(curve["rows"]) != 200:
            raise RuntimeError(f"{label} does not contain exactly 200 rows")
        if not np.array_equal(curve["step"], np.arange(1, 201)):
            raise RuntimeError(f"{label} steps are not exactly 1..200")
        for field in (
            "energy",
            "energy_sd",
            "imaginary_energy",
            "loss",
            "mean_log_probability",
            "step_seconds",
        ):
            if not np.all(np.isfinite(curve[field])):
                raise RuntimeError(f"{label} contains non-finite {field}")

    matched_fields = {
        "lattice_size": (
            option_protocol["lattice_size"],
            moss_protocol["lattice_size"],
        ),
        "samples_per_step": (
            option_protocol["samples_per_step"],
            moss_protocol["samples_per_step"],
        ),
        "steps": (option_protocol["steps"], moss_protocol["steps"]),
        "learning_rate": (
            option_protocol["learning_rate"],
            moss_protocol["learning_rate"],
        ),
        "seed": (option_protocol["seed"], moss_protocol["seed"]),
        "boundary_condition": (
            option_protocol["boundary_condition"],
            moss_protocol["boundary_condition"],
        ),
    }
    for field, pair in matched_fields.items():
        if pair[0] != pair[1]:
            raise RuntimeError(f"protocol mismatch for {field}: {pair}")

    thresholds = (0.0, -0.05, -0.1, -0.2, -0.3, -0.4, -0.5, -0.55, -0.57)
    intervals = ((1, 20), (21, 60), (61, 110), (111, 200))

    def summarize(curve, result, parameter_count):
        energy = curve["energy"]
        return {
            "parameter_count": parameter_count,
            "first_energy_per_site": float(energy[0]),
            "final_energy_per_site": float(energy[-1]),
            "best_energy_per_site": float(np.min(energy)),
            "best_energy_step": int(np.argmin(energy) + 1),
            "last_10_mean_energy_per_site": float(np.mean(energy[-10:])),
            "training_seconds": float(np.sum(curve["step_seconds"])),
            "post_trace_median_step_seconds": float(
                np.median(curve["step_seconds"][1:])
            ),
            "first_threshold_steps": {
                str(threshold): first_threshold_step(energy, threshold)
                for threshold in thresholds
            },
            "segments": {
                f"{start}-{stop}": {
                    **segment(energy, start, stop),
                    "mean_local_energy_sd_per_site": float(
                        np.mean(curve["energy_sd"][start - 1 : stop])
                    ),
                    "mean_log_probability": float(
                        np.mean(
                            curve["mean_log_probability"][start - 1 : stop]
                        )
                    ),
                }
                for start, stop in intervals
            },
            "mean_local_energy_sd_per_site_last_20": float(
                np.mean(curve["energy_sd"][-20:])
            ),
            "mean_log_probability_last_20": float(
                np.mean(curve["mean_log_probability"][-20:])
            ),
            "result_training_seconds": result["training_seconds"],
        }

    option_summary = summarize(
        option,
        option_result,
        option_protocol["parameter_count"],
    )
    moss_summary = summarize(
        moss,
        moss_result,
        moss_result["parameter_count"],
    )
    comparison = {
        "curve_correlation": float(
            np.corrcoef(option["energy"], moss["energy"])[0, 1]
        ),
        "curve_rmse": float(
            np.sqrt(np.mean((option["energy"] - moss["energy"]) ** 2))
        ),
        "final_option05_minus_moss": (
            option_summary["final_energy_per_site"]
            - moss_summary["final_energy_per_site"]
        ),
        "last10_option05_minus_moss": (
            option_summary["last_10_mean_energy_per_site"]
            - moss_summary["last_10_mean_energy_per_site"]
        ),
        "parameter_option05_minus_moss": (
            option_summary["parameter_count"] - moss_summary["parameter_count"]
        ),
        "runtime_ratio_option05_over_moss": (
            option_summary["training_seconds"] / moss_summary["training_seconds"]
        ),
        "fixed_sample_hamiltonian_max_abs_delta": 9.536744300930877e-07,
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    payload = {
        "comparison_identity": {
            "option_05": "H128 shallow Sine K5 A4 D8 G8, 57,828 parameters",
            "moss": "H70 MDPeriodic, 60,344 parameters",
            "interpretation_of_user_h60": (
                "approximately 60k-parameter Moss model; hidden width is H70"
            ),
            "matched_fields": matched_fields,
            "one_seed_only": True,
        },
        "option_05": option_summary,
        "moss_h70": moss_summary,
        "comparison": comparison,
    }
    (OUTPUT / "numeric-summary.json").write_text(json.dumps(payload, indent=2))

    with (OUTPUT / "numeric-summary.csv").open("w", newline="") as handle:
        fields = (
            "model",
            "parameters",
            "first_energy_per_site",
            "final_energy_per_site",
            "best_energy_per_site",
            "best_energy_step",
            "last_10_mean_energy_per_site",
            "training_seconds",
            "post_trace_median_step_seconds",
            "mean_log_probability_last_20",
            "mean_local_energy_sd_per_site_last_20",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for label, summary in (
            ("Option 05 wide Sine", option_summary),
            ("Moss H70", moss_summary),
        ):
            writer.writerow(
                {
                    "model": label,
                    "parameters": summary["parameter_count"],
                    **{field: summary[field] for field in fields[2:]},
                }
            )

    with (OUTPUT / "combined-curves.csv").open("w", newline="") as handle:
        fields = (
            "model",
            "step",
            "energy_per_site",
            "energy_sd_per_site",
            "mean_log_probability",
            "step_seconds",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for label, curve in (("Option 05 wide Sine", option), ("Moss H70", moss)):
            for index, step in enumerate(curve["step"]):
                writer.writerow(
                    {
                        "model": label,
                        "step": int(step),
                        "energy_per_site": curve["energy"][index],
                        "energy_sd_per_site": curve["energy_sd"][index],
                        "mean_log_probability": curve["mean_log_probability"][index],
                        "step_seconds": curve["step_seconds"][index],
                    }
                )

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )
    colors = {"Option 05 wide Sine": "#D55E00", "Moss H70": "#0072B2"}
    styles = {"Option 05 wide Sine": "-", "Moss H70": "--"}

    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    for label, curve in (("Option 05 wide Sine", option), ("Moss H70", moss)):
        color = colors[label]
        ax.plot(
            curve["step"],
            curve["energy"],
            color=color,
            alpha=0.24,
            linewidth=0.8,
        )
        rolling = trailing_mean(curve["energy"])
        ax.plot(
            curve["step"][9:],
            rolling,
            color=color,
            linestyle=styles[label],
            linewidth=2.0,
            label=f"{label} (10-step mean)",
        )
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Training step (energy sampled before update)")
    ax.set_ylabel("Energy per site, E/N")
    ax.set_xlim(1, 200)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    save_figure(fig, FIGURES / "figure-01-energy-trajectory-comparison")

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True, constrained_layout=True)
    for label, curve in (("Option 05 wide Sine", option), ("Moss H70", moss)):
        color = colors[label]
        axes[0].plot(
            curve["step"][9:],
            trailing_mean(curve["mean_log_probability"]),
            color=color,
            linestyle=styles[label],
            linewidth=1.8,
            label=label,
        )
        axes[1].plot(
            curve["step"][9:],
            trailing_mean(curve["energy_sd"]),
            color=color,
            linestyle=styles[label],
            linewidth=1.8,
            label=label,
        )
    axes[0].set_ylabel("Mean sampled log P(s)\n(10-step mean)")
    axes[1].set_ylabel("Local-energy SD/site\n(10-step mean)")
    axes[1].set_xlabel("Training step")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False)
    save_figure(fig, FIGURES / "figure-02-concentration-and-variability")

    report = f"""# Option 05 versus approximately-60k Moss RNN trend analysis

## Comparison identity

The phrase `H=60 model` is interpreted as the approximately 60k-parameter Moss
control that was actually run: hidden width H70 with 60,344 parameters. No H60
hidden-width artifact exists in the workspace. Option 05 has H128 but 57,828
parameters because its recurrence is factorized through five A4/D8 Sine branches.

The runs match on periodic L10, seed 101, 100 samples/update, 200 rows, Adam
learning rate 5e-4, complex phase learning, and no Marshall/U(1)/C4v constraint.
They differ in model structure, TensorFlow/Keras runtime, and local-energy
batching. A fixed-sample check found the two Hamiltonian evaluators agree to
`{comparison['fixed_sample_hamiltonian_max_abs_delta']:.3e}`, so normalization is
not a credible explanation for the trend difference.

## Numeric comparison

| Metric | Option 05 wide Sine | Moss H70 |
|---|---:|---:|
| Parameters | {option_summary['parameter_count']:,} | {moss_summary['parameter_count']:,} |
| First E/site | {option_summary['first_energy_per_site']:.8f} | {moss_summary['first_energy_per_site']:.8f} |
| Final E/site | {option_summary['final_energy_per_site']:.8f} | {moss_summary['final_energy_per_site']:.8f} |
| Best E/site | {option_summary['best_energy_per_site']:.8f} | {moss_summary['best_energy_per_site']:.8f} |
| Last-10 mean E/site | {option_summary['last_10_mean_energy_per_site']:.8f} | {moss_summary['last_10_mean_energy_per_site']:.8f} |
| First step <= -0.5 | {option_summary['first_threshold_steps']['-0.5']} | {moss_summary['first_threshold_steps']['-0.5']} |
| First step <= -0.55 | {option_summary['first_threshold_steps']['-0.55']} | {moss_summary['first_threshold_steps']['-0.55']} |
| Last-20 mean log P(s) | {option_summary['mean_log_probability_last_20']:.4f} | {moss_summary['mean_log_probability_last_20']:.4f} |
| Last-20 local-energy SD/site | {option_summary['mean_local_energy_sd_per_site_last_20']:.6f} | {moss_summary['mean_local_energy_sd_per_site_last_20']:.6f} |
| Training seconds | {option_summary['training_seconds']:.3f} | {moss_summary['training_seconds']:.3f} |

## Evidence-backed interpretation

1. The trajectories are strongly related (`r={comparison['curve_correlation']:.4f}`)
   and finish in nearly the same basin. Option 05 reaches -0.55 at step
   {option_summary['first_threshold_steps']['-0.55']}, then largely plateaus;
   Moss reaches it at step {moss_summary['first_threshold_steps']['-0.55']} but
   continues improving through the final window.
2. Option 05 concentrates its sampled distribution much more strongly: its
   last-20 mean log P(s) moves to
   {option_summary['mean_log_probability_last_20']:.2f}, versus
   {moss_summary['mean_log_probability_last_20']:.2f} for Moss. Since on-policy
   mean log P estimates negative configuration entropy, this supports rapid
   basin capture followed by reduced exploration.
3. Option 05 also retains higher late local-energy variability
   ({option_summary['mean_local_energy_sd_per_site_last_20']:.5f} versus
   {moss_summary['mean_local_energy_sd_per_site_last_20']:.5f} per site). This
   makes its favorable row-200 endpoint less representative than its last-10
   mean; Moss has the better last-10 mean by
   {comparison['last10_option05_minus_moss']:.5f}/site.
4. The most plausible structural cause is the recurrence: Option 05 uses a
   one-dimensional snake TKAN whose five trainable-frequency Sine branches gate
   a positive sigmoid candidate/cell update. Moss uses a signed tanh candidate
   and direct four-neighbour 2D state mixing. The former can switch rapidly when
   the Sine output gate aligns, while the latter supports smoother continued
   spatial refinement.
5. This is not causally isolated. Seed 101 produces different initial tensors
   and Monte Carlo streams across the two architectures and TensorFlow runtimes.
   Option 05 uses 50 sample chunks of two; Moss uses one vectorized call. Those
   paths are mathematically equivalent but differ in floating-point order and
   execution runtime.

## Claim candidate

- Claim:
  - Source evidence: two complete 200-row curves, protocols, checkpoints, and the fixed-sample Hamiltonian check.
  - Allowed wording: In seed 101, Option 05 entered its low-energy basin earlier and then plateaued, while the approximately-60k Moss H70 model improved more gradually and had the lower last-10 mean.
  - Forbidden stronger wording: SineKAN intrinsically converges faster, or Moss is generally more stable.
  - Uncertainty: one seed, different initialization/runtime, no post-checkpoint evaluation, and no gate/gradient diagnostic logs.
  - Next check: run seeds 101, 202, and 303 using one shared trainer/evaluator and log entropy, gate means, gradient norm, and local-energy variance.
  - Decision: keep as a mechanistic hypothesis and finite-budget observation, not a causal conclusion.
"""
    (OUTPUT / "analysis-report.md").write_text(report)

    stats = f"""# Statistical appendix

- Independent units: one seed per architecture. No inferential test is valid.
- Sequential rows are optimizer-dependent and are not independent replicates.
- Energy direction: lower is better.
- Curve correlation: {comparison['curve_correlation']:.8f}; this is descriptive temporal similarity, not statistical evidence across seeds.
- Curve RMSE: {comparison['curve_rmse']:.8f} energy/site.
- Final Option05-Moss difference: {comparison['final_option05_minus_moss']:.8f} energy/site.
- Last-10 Option05-Moss difference: {comparison['last10_option05_minus_moss']:.8f} energy/site.
- Hamiltonian fixed-sample maximum absolute difference: {comparison['fixed_sample_hamiltonian_max_abs_delta']:.3e}.
- Error ribbons in the source Option 05 figure are within-update Monte Carlo SEM, not seed uncertainty.
- Mean sampled log probability is used as an on-policy concentration/negative-entropy proxy; it is not a direct entanglement measure.
"""
    (OUTPUT / "stats-appendix.md").write_text(stats)

    catalog = """# Figure catalog

## Figure 1: energy trajectory comparison

- Purpose: show where the two matched-budget trajectories differ in optimization timing.
- Data: both complete 200-row training CSVs.
- Lines: faint raw per-step estimates and opaque trailing-10 means.
- Observation: Option 05 descends earlier and plateaus around steps 110-180; Moss descends more gradually and continues improving later.
- Caveat: one seed; the curves are not independent statistical samples.

## Figure 2: concentration and variability diagnostics

- Purpose: test whether the different energy shapes coincide with probability concentration and local-energy variability.
- Top: trailing-10 mean of on-policy mean log P(s); less negative means a more concentrated sampled distribution.
- Bottom: trailing-10 mean of local-energy standard deviation per site.
- Observation: Option 05 concentrates much more and retains higher late local-energy variability.
- Caveat: these diagnostics support an optimization interpretation but do not identify a unique architectural cause.
"""
    (OUTPUT / "figure-catalog.md").write_text(catalog)

    manifest = {
        "option_05_protocol": str(OPTION_ROOT / "protocol.json"),
        "option_05_curve": str(OPTION_ROOT / "training.csv"),
        "option_05_result": str(OPTION_ROOT / "result.json"),
        "moss_h70_protocol": str(MOSS_ROOT / "protocol.json"),
        "moss_h70_curve": str(MOSS_ROOT / "training.csv"),
        "moss_h70_result": str(MOSS_ROOT / "result.json"),
    }
    (OUTPUT / "source-manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
