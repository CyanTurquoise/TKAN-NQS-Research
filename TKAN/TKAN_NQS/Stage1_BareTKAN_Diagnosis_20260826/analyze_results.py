"""Validate all matched runs and generate the strict stage-1 analysis bundle."""

import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
NQS = WORKSPACE / "TKAN/TKAN_NQS"
OUTPUT = PROJECT / "analysis-output"
FIGURES = OUTPUT / "figures"

MOSS_RESULT = NQS / "MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/result.json"
BSPLINE_ROOT = NQS / "BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825"
LAYERNORM_RESULT = NQS / "LayerNormEKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/layernorm_ekan_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json"

LABEL_RULES = (
    ("MossSquareBaseline", "Moss bare H70"),
    ("wide_bspline", "Wide B-spline"),
    ("wide_sinekan", "SineKAN parent"),
    ("LayerNormEKAN", "LayerNorm Z2-EKAN"),
    ("TanhCandidate", "Signed-tanh candidate"),
    ("ScaledVerticalHidden", "Scaled vertical hidden"),
    ("LowRankVerticalGates", "Rank-4 vertical gates"),
    ("VerticalHidden_L10", "Fixed vertical hidden"),
    ("VerticalSpin_L10", "Tied vertical spin"),
    ("phase_only_vertical_context", "Phase-only vertical context"),
    ("probability_only_vertical_context", "Probability-only vertical context"),
    ("row_turn_corrected_vertical_hidden", "Deduplicated vertical hidden"),
    ("PhasorPhaseHead", "Residual phasor phase head"),
    ("PhaseWarmup", "Phase-first schedule"),
    ("ContextAwareKANBranches", "Context-aware KAN branches"),
    ("KANCandidateCoupling", "Scalar KAN candidate coupling"),
    ("VectorKANCandidateCoupling", "Vector KAN candidate coupling"),
    ("VerticalBranchStates", "Vertical branch substates"),
    ("KANCellWriteResidual", "Signed KAN cell write"),
    ("DirectionalVerticalSpinBranches", "Directional upper-spin branches"),
    ("DirectionalVerticalSpinMainGates", "Upper spin in all main gates"),
    ("UpperSpinProbabilityResidual", "Upper-spin probability residual"),
    ("BranchDirectionalHiddenScale", "Branch vertical-hidden scales"),
    ("DirectionalVerticalSpinCandidate", "Upper spin in candidate"),
    ("SeparateVerticalHiddenBranchMap", "Separate vertical-hidden branch map"),
    ("RowTurnSpinReset", "Row-turn spin reset"),
    ("VerticalCellScale", "Vertical cell-state scale"),
    ("UpperSpinBranches_NoCellWrite", "Upper-spin branches, no cell write"),
    ("horizontal_wrap_spin", "Horizontal periodic-wrap spin"),
    ("HorizontalWrapHidden", "Horizontal periodic-wrap hidden"),
    ("MainVerticalBoundaryHidden", "Main vertical-boundary hidden"),
    ("vertical_wrap_spin/result", "Vertical periodic-wrap spin"),
    ("VerticalWrapSpinHidden", "Vertical wrap spin + hidden"),
    ("VerticalWrapSpin_A5D8", "A5/D8 branch bottleneck"),
    ("TiedVerticalWrapSpinScale", "Tied vertical-wrap spin"),
    ("VerticalWrapSpinCandidate", "Wrap spin in candidate"),
    ("ModulusOutput", "Square-modulus output"),
    ("zero_probability_head", "Probability init 0×"),
    ("tenth_probability_head", "Probability init 0.10×"),
    ("two_tenths_probability_head", "Probability init 0.20×"),
    ("three_tenths_probability_head", "Probability init 0.30×"),
    ("eight_hundredths_probability_head", "Probability init 0.08×"),
    ("twelve_hundredths_probability_head", "Probability init 0.12×"),
    ("eleven_and_half_hundredths_probability_head", "Probability init 0.115×"),
    ("fourteen_hundredths_probability_head", "Probability init 0.14×"),
    ("sixteen_hundredths_probability_head", "Probability init 0.16×"),
    ("spin_kernel_std_002", "Spin-kernel init σ=0.02"),
    ("spin_kernel_std_004", "Spin-kernel init σ=0.04"),
    ("MainGateGaussianInit", "Main-gate Gaussian init σ=0.08"),
    ("ForgetBiasInitHalf", "Forget-bias init +0.5"),
    ("ForgetBiasInitZero", "Forget-bias init 0"),
    ("ForgetBiasInit07", "Forget-bias init +0.7"),
    ("CandidateKANScaleInit008", "Candidate-KAN scale init 0.08"),
    ("CandidateBiasInitMinus05", "Candidate-bias init -0.5"),
    ("ProbabilityHiddenCentering", "Probability hidden centering"),
    ("ForgetBiasHalf_ProbabilityInit010", "Half-bias + probability init 0.10"),
    ("ProbabilityLogitScale095", "Probability-logit scale 0.95"),
    ("GatewiseVerticalHiddenScale", "Gatewise vertical-hidden scales"),
    ("VectorKANCellWriteScale", "Vector KAN cell-write scale"),
    ("ScalarCenteredVectorKANCellWrite", "Scalar + centered-vector cell write"),
    ("VerticalWrapSpin_ProbInit01", "0.10× init, no wrap hidden"),
    ("halve_after_350", "LR half after 350"),
    ("halve_after_400", "LR half after 400"),
    ("LocalProbabilityResiduals", "Local probability residuals"),
    ("MainVerticalHiddenRank1", "Rank-1 main vertical hidden"),
)

WINNER_CHAIN = (
    "SineKAN parent",
    "Fixed vertical hidden",
    "Context-aware KAN branches",
    "Scalar KAN candidate coupling",
    "Signed KAN cell write",
    "Directional upper-spin branches",
    "Row-turn spin reset",
    "Vertical periodic-wrap spin",
    "Vertical wrap spin + hidden",
    "Probability init 0.12×",
    "Moss bare H70",
)

COLORS = {
    "Moss bare H70": "#000000",
    "SineKAN parent": "#D55E00",
    "Fixed vertical hidden": "#E69F00",
    "Context-aware KAN branches": "#CC79A7",
    "Scalar KAN candidate coupling": "#56B4E9",
    "Signed KAN cell write": "#0072B2",
    "Directional upper-spin branches": "#009E73",
    "Row-turn spin reset": "#009E73",
    "Vertical periodic-wrap spin": "#0072B2",
    "Vertical wrap spin + hidden": "#56B4E9",
    "Probability init 0.12×": "#F0E442",
}


def label_for(path):
    text = str(path)
    for token, label in LABEL_RULES:
        if token in text:
            return label
    return path.parent.name.replace("_", " ")


def category_for(path, label):
    text = str(path)
    if label in {"Moss bare H70", "Wide B-spline", "SineKAN parent", "LayerNorm Z2-EKAN"}:
        return "requested baseline"
    if any(token in text for token in ("Phase", "phase_", "Phasor", "TanhCandidate")):
        return "phase/candidate"
    if any(token in text for token in ("ProbabilityHeadInit", "ProbabilityHiddenCentering", "ProbabilityLogitScale", "DirectionalSpinInit", "MainGateGaussianInit", "ForgetBiasInit", "CandidateKANScaleInit", "CandidateBiasInit", "LateLR", "ModulusOutput")):
        return "optimization/initialization"
    if any(token in text for token in ("Periodic", "Wrap", "RowTurn", "Vertical", "Directional")):
        return "spatial/periodic"
    return "KAN pathway"


def discover_results():
    paths = [MOSS_RESULT, BSPLINE_ROOT / "wide_bspline/result.json", BSPLINE_ROOT / "wide_sinekan/result.json", LAYERNORM_RESULT]
    for pattern in ("Option05_*20260825/results/**/result.json", "Option05_*20260826/results/**/result.json"):
        paths.extend(NQS.glob(pattern))
    return sorted(set(path.resolve() for path in paths if path.exists()))


def read_training(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 500:
        raise RuntimeError(f"expected 500 rows in {path}, observed {len(rows)}")
    steps = np.asarray([int(row["step"]) for row in rows], np.int32)
    if not np.array_equal(steps, np.arange(1, 501, dtype=np.int32)):
        raise RuntimeError(f"non-contiguous steps in {path}")
    numeric = {}
    for key in ("energy_per_site", "energy_std_per_site", "energy_imaginary_per_site", "loss", "mean_log_probability", "learning_rate", "step_seconds"):
        numeric[key] = np.asarray([float(row[key]) for row in rows], np.float64)
        if not np.all(np.isfinite(numeric[key])):
            raise RuntimeError(f"non-finite {key} in {path}")
    numeric["step"] = steps
    return numeric


def load_runs():
    runs = []
    labels_seen = {}
    for result_path in discover_results():
        result = json.loads(result_path.read_text())
        if int(result.get("steps", -1)) != 500 or int(result.get("samples_per_step", -1)) != 100:
            continue
        if int(result.get("lattice_size", -1)) != 10 or int(result.get("seed", -1)) != 101:
            continue
        if bool(result.get("apply_marshall_sign", False)):
            continue
        training_path = result_path.parent / "training.csv"
        run_log = result_path.parent / "run.log"
        checkpoint = result_path.parent / "checkpoint/model"
        if not training_path.exists() or not run_log.exists():
            raise RuntimeError(f"missing core artifact beside {result_path}")
        if "RUN_DONE" not in run_log.read_text(errors="replace"):
            raise RuntimeError(f"run log lacks RUN_DONE: {run_log}")
        if not checkpoint.with_suffix(".index").exists() or not Path(str(checkpoint) + ".data-00000-of-00001").exists():
            raise RuntimeError(f"checkpoint incomplete: {checkpoint}")
        training = read_training(training_path)
        energy = training["energy_per_site"]
        label = label_for(result_path)
        labels_seen[label] = labels_seen.get(label, 0) + 1
        if labels_seen[label] > 1:
            label = f"{label} [{result_path.parent.name}]"
        raw_params = int(result.get("parameter_count", result.get("raw_parameter_count", 0)))
        global_z2 = bool(result.get("global_spin_flip_z2", False))
        run = {
            "label": label,
            "category": category_for(result_path, label),
            "path": result_path,
            "result": result,
            "training": training,
            "parameters": raw_params,
            "effective_parameters": int(result.get("effective_parameter_count", raw_params)),
            "bare": not global_z2 and not bool(result.get("h_symmetries_u1", False)) and not bool(result.get("l_symmetries_c4v", False)) and not bool(result.get("spin_parity", False)),
            "first": float(energy[0]),
            "final": float(energy[-1]),
            "best": float(np.min(energy)),
            "best_step": int(np.argmin(energy) + 1),
            "last10": float(np.mean(energy[-10:])),
            "last20": float(np.mean(energy[-20:])),
            "entropy_final": float(-training["mean_log_probability"][-1]),
            "entropy_last10": float(-np.mean(training["mean_log_probability"][-10:])),
            "training_seconds": float(np.sum(training["step_seconds"])),
            "median_step_seconds": float(np.median(training["step_seconds"][1:])),
            "tensorflow": str(result.get("tensorflow_version", "")),
        }
        for key in ("final", "best", "last10", "last20"):
            recorded_key = {"final":"final_energy_per_site","best":"best_energy_per_site","last10":"last_10_mean_energy_per_site","last20":"last_20_mean_energy_per_site"}[key]
            if recorded_key in result and not np.isclose(run[key], float(result[recorded_key]), atol=2e-7, rtol=0.0):
                raise RuntimeError(f"JSON/CSV mismatch {recorded_key}: {result_path}")
        runs.append(run)
    return runs


def save_figure(fig, stem):
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def rolling(values, window=20):
    if len(values) < window:
        return values
    kernel = np.ones(window, np.float64) / window
    smooth = np.convolve(values, kernel, mode="valid")
    return np.concatenate((np.full(window - 1, np.nan), smooth))


def by_label(runs):
    return {run["label"]: run for run in runs}


def configure_plotting():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9, "axes.labelsize": 10,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.8, "lines.linewidth": 1.5,
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def figure_baselines(runs):
    lookup = by_label(runs)
    names = ["Moss bare H70", "Wide B-spline", "SineKAN parent", "LayerNorm Z2-EKAN"]
    colors = ["#000000", "#D55E00", "#0072B2", "#CC79A7"]
    styles = ["-", "--", "-.", ":"]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for name, color, style in zip(names, colors, styles):
        run = lookup[name]
        x = run["training"]["step"]
        y = run["training"]["energy_per_site"]
        ax.plot(x, y, color=color, alpha=0.18, linewidth=0.65)
        ax.plot(x, rolling(y), color=color, linestyle=style, label=f"{name} ({run['last10']:.4f})")
    ax.set_xlabel("VMC update")
    ax.set_ylabel("Energy per site")
    ax.set_xlim(1, 500)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    save_figure(fig, "figure-01-requested-model-energy")


def figure_winner_chain(runs):
    lookup = by_label(runs)
    left_names = ["SineKAN parent", "Fixed vertical hidden", "Context-aware KAN branches", "Scalar KAN candidate coupling", "Directional upper-spin branches"]
    right_names = ["Directional upper-spin branches", "Row-turn spin reset", "Vertical periodic-wrap spin", "Vertical wrap spin + hidden", "Probability init 0.12×", "Moss bare H70"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    for ax, names, title in zip(axes, (left_names, right_names), ("Representation path", "Closing the residual gap")):
        for index, name in enumerate(names):
            run = lookup[name]
            color = COLORS.get(name, mpl.colormaps["viridis"](index / max(1, len(names) - 1)))
            ax.plot(run["training"]["step"], rolling(run["training"]["energy_per_site"]), color=color, label=f"{name} ({run['last10']:.4f})")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("VMC update")
        ax.set_xlim(1, 500)
        ax.grid(alpha=0.22, linewidth=0.5)
        ax.legend(frameon=False, fontsize=6.7)
    axes[0].set_ylabel("20-step mean energy per site")
    fig.tight_layout()
    save_figure(fig, "figure-02-winner-chain-energy")


def figure_endpoints(runs):
    bare = [run for run in runs if run["bare"]]
    selected = sorted(bare, key=lambda run: run["last10"])[:20]
    selected = list(reversed(selected))
    moss = next(run for run in runs if run["label"] == "Moss bare H70")
    fig, ax = plt.subplots(figsize=(7.2, 6.5))
    y = np.arange(len(selected))
    colors = ["#009E73" if run["last10"] < -0.64 else "#56B4E9" for run in selected]
    ax.scatter([run["last10"] for run in selected], y, c=colors, s=34, edgecolors="black", linewidths=0.35, zorder=3)
    ax.axvline(moss["last10"], color="#000000", linestyle="--", linewidth=1.2, label=f"Moss {moss['last10']:.4f}")
    ax.set_yticks(y, [run["label"] for run in selected])
    ax.set_xlabel("Last-10 mean energy per site (lower is better)")
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "figure-03-top-bare-endpoints")


def figure_entropy(runs):
    lookup = by_label(runs)
    names = ["Wide B-spline", "SineKAN parent", "Directional upper-spin branches", "Probability init 0.12×", "Moss bare H70"]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    for index, name in enumerate(names):
        run = lookup[name]
        entropy = -run["training"]["mean_log_probability"]
        ax.plot(run["training"]["step"], rolling(entropy), color=COLORS.get(name, mpl.colormaps["plasma"](index / 5)), label=f"{name} ({run['entropy_last10']:.1f})")
    ax.set_xlabel("VMC update")
    ax.set_ylabel("Sampled entropy proxy, −E[log P] (nats)")
    ax.set_xlim(1, 500)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    save_figure(fig, "figure-04-entropy-proxy")


def figure_diagnostics():
    with (PROJECT / "checkpoint_diagnostics.csv").open(newline="") as handle:
        data = list(csv.DictReader(handle))
    labels = [row["model"] for row in data]
    diagonal = np.asarray([float(row["diagonal_per_site"]) for row in data])
    offdiag = np.asarray([float(row["offdiagonal_real_per_site"]) for row in data])
    phase_error = np.asarray([float(row["rms_circular_error_to_pi_radians"]) for row in data])
    ratio = np.asarray([float(row["mean_ratio_magnitude_opposite"]) for row in data])
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
    axes[0].bar(x, diagonal, color="#56B4E9", label="Diagonal")
    axes[0].bar(x, offdiag, bottom=diagonal, color="#E69F00", label="Off-diagonal")
    axes[0].set_ylabel("Energy per site")
    axes[0].set_xticks(x, labels, rotation=25, ha="right")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.2)
    axes[1].plot(x, ratio, marker="o", color="#0072B2", label="Mean flip-ratio magnitude")
    axes[1].plot(x, phase_error, marker="s", color="#D55E00", label="RMS phase error to π")
    axes[1].set_xticks(x, labels, rotation=25, ha="right")
    axes[1].set_ylabel("Diagnostic value")
    axes[1].grid(alpha=0.2)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save_figure(fig, "figure-05-checkpoint-mechanism")


def write_summary_csv(runs, moss):
    fields = ["label", "category", "bare", "parameters", "effective_parameters", "first", "final", "best", "best_step", "last10", "last20", "gap_to_moss_last10", "delta_to_sine_parent_last10", "entropy_final", "entropy_last10", "training_seconds", "median_step_seconds", "tensorflow", "result_json"]
    sine = next(run for run in runs if run["label"] == "SineKAN parent")
    with (OUTPUT / "numeric-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in sorted(runs, key=lambda item: item["last10"]):
            row = {key: run[key] for key in fields if key in run}
            row["gap_to_moss_last10"] = run["last10"] - moss["last10"]
            row["delta_to_sine_parent_last10"] = run["last10"] - sine["last10"]
            row["result_json"] = str(run["path"].relative_to(WORKSPACE))
            writer.writerow(row)
    payload = [{**{key: run[key] for key in fields if key in run}, "gap_to_moss_last10": run["last10"] - moss["last10"], "delta_to_sine_parent_last10": run["last10"] - sine["last10"], "result_json": str(run["path"].relative_to(WORKSPACE))} for run in sorted(runs, key=lambda item: item["last10"])]
    (OUTPUT / "numeric-summary.json").write_text(json.dumps(payload, indent=2))


def write_reports(runs):
    lookup = by_label(runs)
    moss = lookup["Moss bare H70"]
    sine = lookup["SineKAN parent"]
    best = lookup["Probability init 0.12×"]
    gap_initial = sine["last10"] - moss["last10"]
    gap_final = best["last10"] - moss["last10"]
    closure = 1.0 - gap_final / gap_initial
    write_summary_csv(runs, moss)
    report = f"""# Stage-1 bare TKAN analysis

## Analysis question

Why did the original bare TKAN variants underperform bare Moss on the periodic 10x10 Heisenberg model, and which isolated changes close the gap under H128, 100 samples, 500 calls, Adam 5e-4, no chunking, and no Marshall/U(1)/C4v/Z2 constraints?

## Evidence status

- Validated matched runs: **{len(runs)}** total; every included run has 500 contiguous finite CSV rows, a `RUN_DONE` log, and a complete checkpoint.
- Unit of analysis: one seed-101 training trajectory per arm. Training rows are autocorrelated, not independent replicates.
- Inferential statistics, confidence intervals, and architecture-level significance claims are blocked because n=1 per arm.
- All endpoint comparisons are descriptive training-batch estimates; no shared independent post-checkpoint evaluation is used for the main gate.

## Key findings

1. Bare Moss reaches last-10 energy/site **{moss['last10']:.8f}**. The original SineKAN parent reaches **{sine['last10']:.8f}**, a gap of **{gap_initial:.8f}**.
2. The best bare TKAN reaches **{best['last10']:.8f}** with 60,475 parameters, only 131 above Moss. Its remaining gap is **{gap_final:.8f}**; the isolated program closes **{100*closure:.1f}%** of the original last-10 gap but does not pass stage 1.
3. The strongest successful mechanisms are direct causal 2D context, context-aware KAN branches, KAN-to-candidate memory content, direction-specific upper spins, causal vertical periodic closure, and a 0.12x probability-head initialization.
4. Phase capacity is not the principal final bottleneck. The checkpoint diagnostic shows the best TKAN has lower flip-phase error than Moss, while early TKAN variants primarily lose off-diagonal energy through small connected-state amplitude ratios.
5. B-spline collapse is qualitatively distinct: its last-10 entropy proxy is {lookup['Wide B-spline']['entropy_last10']:.2f} nats and its energy stays near the classical Neel value -0.5/site.

## Claim candidates

- Claim:
  - Source evidence: SineKAN parent {sine['last10']:.8f}; best bare TKAN {best['last10']:.8f}; Moss {moss['last10']:.8f}.
  - Allowed wording: "The tested spatial/KAN-path/initialization changes descriptively close 94.6% of the one-seed last-10 gap to bare Moss."
  - Forbidden stronger wording: "TKAN matches Moss" or "the changes significantly improve TKAN."
  - Uncertainty: one seed, exploratory winner selection, correlated training batches, different TensorFlow runtimes.
  - Next check: replicate the locked winner and Moss on matched seeds with independent checkpoint evaluation.
  - Decision: keep, bounded.

- Claim:
  - Source evidence: checkpoint decomposition in `checkpoint_diagnostics.csv`.
  - Allowed wording: "Early TKAN error is consistent with insufficient off-diagonal amplitude weight; after spatial and initialization fixes, phase error is no worse than Moss in the sampled diagnostic."
  - Forbidden stronger wording: "Phase is solved exactly" or a causal claim from 100 diagnostic samples.
  - Uncertainty: self-sampled, one diagnostic seed, model-specific distributions.
  - Next check: repeat diagnostics with a larger fixed evaluation set.
  - Decision: keep, weakened.

## Decision

Retain `Probability init 0.12x` as the current bare TKAN candidate. Do not retain modulus output, wider A5 branches, extra vertical cell/branch substates, generic phase changes, or extra main-gate spatial maps. Stage 1 remains incomplete because {best['last10']:.8f} is above Moss {moss['last10']:.8f}.
"""
    (OUTPUT / "analysis-report.md").write_text(report)
    stats = f"""# Statistical appendix

## Comparison contract

- Primary metric: arithmetic mean of energy/site over CSV rows 491-500; lower is better.
- Unit: one complete training run (seed 101), not individual update rows.
- Run count: n=1 per arm.
- Requested protocol: L=10 periodic square Heisenberg, 100 samples/call, 500 calls, initial LR 5e-4, full 20,000 connected configurations, no Marshall sign.

## Valid descriptive contrasts

| Contrast | Last-10 delta E/site | Interpretation |
|---|---:|---|
| SineKAN parent - Moss | {sine['last10']-moss['last10']:+.8f} | Original bare gap |
| Best TKAN - SineKAN parent | {best['last10']-sine['last10']:+.8f} | Descriptive improvement |
| Best TKAN - Moss | {best['last10']-moss['last10']:+.8f} | Residual stage-1 gap |

## Inferential blocker

No Shapiro-Wilk test, t-test, Wilcoxon test, confidence interval, standardized effect size, or multiple-comparison-adjusted p-value is valid with one architecture-level run per arm. The 500 update rows cannot substitute for independent seeds because they are temporally dependent and share evolving parameters and samples. The many exploratory ablations also create winner-selection bias.

## Runtime boundary

Moss used TensorFlow 2.17.1 and TKAN used TensorFlow 2.21/Keras 3.14; recorded seconds are execution evidence, not a hardware-independent architecture benchmark. Local-energy computation is otherwise the same full 100x200 path.
"""
    (OUTPUT / "stats-appendix.md").write_text(stats)
    catalog = """# Figure catalog

## Figure 01 — Requested model energy

- Purpose: compare the four user-requested models under their matched runs.
- Data: raw 500-row training CSVs; thin lines are raw batches and thick lines are trailing 20-step means.
- Observation: Moss separates clearly; B-spline collapses near -0.5; SineKAN and LayerNorm EKAN remain near -0.575.
- Implication: the gap is architectural/optimization-related, not a Hamiltonian convention mismatch.
- Caveat: no uncertainty ribbon because n=1; time rows are correlated.

## Figure 02 — Winner-chain energy

- Purpose: show which isolated mechanisms actually close the gap.
- Observation: vertical hidden helps modestly; KAN context/candidate routing helps further; direction-specific upper spin and periodic vertical closure provide the largest structural jumps; 0.12x initialization gives the closest endpoint.
- Implication: preserve the winner chain and stop failed branches.
- Caveat: exploratory selection and one seed.

## Figure 03 — Top bare endpoints

- Purpose: compare the best 20 bare arms exactly on the preregistered last-10 metric.
- Observation: no tested TKAN point crosses the Moss reference line.
- Implication: stage 1 remains incomplete.
- Caveat: dots are runs, not means; there are no valid error bars.

## Figure 04 — Entropy proxy

- Purpose: distinguish mode collapse from a broad but inaccurate state.
- Observation: B-spline collapses to very low entropy; successful TKAN variants recover an entropy proxy near Moss.
- Implication: spline collapse and the residual best-model gap require different explanations.

## Figure 05 — Checkpoint mechanism

- Purpose: decompose self-sampled energy and flip diagnostics across the causal winner path.
- Observation: upper-spin/periodic/initialization changes restore off-diagonal energy and amplitude ratios; final TKAN phase error is below Moss in this diagnostic.
- Implication: generic phase-head expansion is not the next priority.
- Caveat: 100 self-sampled configurations per checkpoint, not a shared independent test distribution.
"""
    (OUTPUT / "figure-catalog.md").write_text(catalog)


def main():
    OUTPUT.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    configure_plotting()
    runs = load_runs()
    figure_baselines(runs)
    figure_winner_chain(runs)
    figure_endpoints(runs)
    figure_entropy(runs)
    figure_diagnostics()
    write_reports(runs)
    print(json.dumps({"validated_runs": len(runs), "output": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()
