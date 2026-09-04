"""Validate, summarize, and plot the three paired softmax-versus-MOD runs."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from protocol import BASELINE_ARTIFACTS


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
OUTPUT = PROJECT / "analysis-output"
FIGURES = OUTPUT / "figures"
PAPER = Path(
    "/path/to/private-attachments/"
    "t2cg-kr7y.pdf"
)

PAIR_SPECS = (
    {
        "family": "Moss H70",
        "baseline_key": "moss_h70",
        "mod_arm": "moss_h70_mod",
        "mod_root": PROJECT / "results/moss_h70_mod",
        "parameters": 60_344,
    },
    {
        "family": "Option 5 H128",
        "baseline_key": "option5",
        "mod_arm": "option5_mod",
        "mod_root": PROJECT / "results/option5_mod",
        "parameters": 57_828,
    },
    {
        "family": "Best bare H128",
        "baseline_key": "best_bare",
        "mod_arm": "best_bare_mod",
        "mod_root": PROJECT / "results/best_bare_mod",
        "parameters": 60_475,
    },
)

REQUIRED_COLUMNS = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "learning_rate",
    "step_seconds",
)

BLUE = "#0072B2"
ORANGE = "#E69F00"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    with path.open() as handle:
        return json.load(handle)


def read_training(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames) != REQUIRED_COLUMNS:
            raise RuntimeError(
                f"unexpected columns in {path}: {reader.fieldnames}"
            )
        rows = list(reader)
    if len(rows) != 500:
        raise RuntimeError(f"expected 500 rows in {path}, observed {len(rows)}")
    steps = np.asarray([int(row["step"]) for row in rows], np.int32)
    if not np.array_equal(steps, np.arange(1, 501, dtype=np.int32)):
        raise RuntimeError(f"steps are not exactly 1 through 500 in {path}")
    columns = {"step": steps}
    for name in REQUIRED_COLUMNS[1:]:
        values = np.asarray([row[name] for row in rows], np.float64)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"non-finite {name} in {path}")
        columns[name] = values
    return columns


def summarize_curve(curve, result):
    energy = curve["energy_per_site"]
    seconds = curve["step_seconds"]
    positive_jumps = np.diff(energy)
    return {
        "first_energy_per_site": float(energy[0]),
        "final_energy_per_site": float(energy[-1]),
        "best_energy_per_site": float(np.min(energy)),
        "best_energy_step": int(np.argmin(energy) + 1),
        "last_10_mean_energy_per_site": float(np.mean(energy[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energy[-20:])),
        "last_50_energy_std_per_site": float(np.std(energy[-50:], ddof=1)),
        "largest_positive_energy_jump_per_site": float(np.max(positive_jumps)),
        "largest_positive_energy_jump_step": int(np.argmax(positive_jumps) + 2),
        "training_seconds": float(np.sum(seconds)),
        "post_trace_median_step_seconds": float(np.median(seconds[1:])),
        "reported_training_seconds": result.get("training_seconds"),
    }


def validate_result_against_curve(path, result, summary):
    if result.get("training_rows") != 500:
        raise RuntimeError(f"result does not declare 500 rows: {path}")
    for field in (
        "first_energy_per_site",
        "final_energy_per_site",
        "best_energy_per_site",
        "last_10_mean_energy_per_site",
        "last_20_mean_energy_per_site",
        "training_seconds",
    ):
        if not np.isclose(result[field], summary[field], rtol=0.0, atol=1e-9):
            raise RuntimeError(
                f"{field} mismatch in {path}: result={result[field]} "
                f"curve={summary[field]}"
            )


def load_pairs():
    pairs = []
    manifest = {
        "paper": {
            "path": str(PAPER),
            "sha256": sha256(PAPER),
            "doi": "10.1103/t2cg-kr7y",
        },
        "artifacts": [],
    }
    for spec in PAIR_SPECS:
        baseline_registry = BASELINE_ARTIFACTS[spec["baseline_key"]]
        baseline_training = WORKSPACE / baseline_registry["training"]
        baseline_result_path = WORKSPACE / baseline_registry["result"]
        if sha256(baseline_training) != baseline_registry["training_sha256"]:
            raise RuntimeError(f"baseline training hash mismatch: {baseline_training}")
        if sha256(baseline_result_path) != baseline_registry["result_sha256"]:
            raise RuntimeError(f"baseline result hash mismatch: {baseline_result_path}")

        mod_training = spec["mod_root"] / "training.csv"
        mod_result_path = spec["mod_root"] / "result.json"
        mod_protocol_path = spec["mod_root"] / "protocol.json"
        for path in (mod_training, mod_result_path, mod_protocol_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"missing or empty MOD artifact: {path}")

        baseline_curve = read_training(baseline_training)
        mod_curve = read_training(mod_training)
        baseline_result = read_json(baseline_result_path)
        mod_result = read_json(mod_result_path)
        mod_protocol = read_json(mod_protocol_path)
        if mod_result["arm_id"] != spec["mod_arm"]:
            raise RuntimeError(f"wrong MOD arm in {mod_result_path}")
        if mod_protocol["isolated_change"]["variant"] != "r^2 / sum_k(r_k^2)":
            raise RuntimeError(f"wrong probability map in {mod_protocol_path}")
        if mod_protocol["isolated_change"]["denominator_epsilon"] is not None:
            raise RuntimeError(f"unexpected denominator epsilon in {mod_protocol_path}")
        if mod_protocol["isolated_change"]["probability_clipping"] is not False:
            raise RuntimeError(f"unexpected probability clipping in {mod_protocol_path}")
        for field, expected in (
            ("lattice_size", 10),
            ("samples_per_step", 100),
            ("steps", 500),
            ("learning_rate", 5e-4),
            ("seed", 101),
            ("parameter_count", spec["parameters"]),
        ):
            if mod_protocol[field] != expected:
                raise RuntimeError(
                    f"protocol mismatch {field} in {mod_protocol_path}: "
                    f"{mod_protocol[field]} != {expected}"
                )

        baseline_summary = summarize_curve(baseline_curve, baseline_result)
        mod_summary = summarize_curve(mod_curve, mod_result)
        validate_result_against_curve(
            baseline_result_path,
            baseline_result,
            baseline_summary,
        )
        validate_result_against_curve(
            mod_result_path,
            mod_result,
            mod_summary,
        )
        pairs.append(
            {
                **spec,
                "baseline_curve": baseline_curve,
                "mod_curve": mod_curve,
                "baseline_result": baseline_result,
                "mod_result": mod_result,
                "baseline_summary": baseline_summary,
                "mod_summary": mod_summary,
            }
        )
        for role, path in (
            ("softmax_training", baseline_training),
            ("softmax_result", baseline_result_path),
            ("mod_training", mod_training),
            ("mod_result", mod_result_path),
            ("mod_protocol", mod_protocol_path),
        ):
            manifest["artifacts"].append(
                {
                    "family": spec["family"],
                    "role": role,
                    "path": str(path),
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                }
            )
    return pairs, manifest


def rolling_mean(values, window=10):
    kernel = np.ones(window, np.float64) / window
    return np.convolve(values, kernel, mode="valid")


def plot_energy(pairs):
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.35), sharex=True, sharey=True)
    for axis, pair in zip(axes, pairs):
        steps = pair["baseline_curve"]["step"]
        for label, curve, color, linestyle in (
            ("Softmax", pair["baseline_curve"], BLUE, "-"),
            ("Exact MOD", pair["mod_curve"], ORANGE, "--"),
        ):
            energy = curve["energy_per_site"]
            axis.plot(
                steps,
                energy,
                color=color,
                linewidth=0.65,
                alpha=0.28,
                linestyle=linestyle,
            )
            axis.plot(
                steps[9:],
                rolling_mean(energy, 10),
                color=color,
                linewidth=1.7,
                linestyle=linestyle,
                label=f"{label} (10-step mean)",
            )
        axis.set_title(pair["family"])
        axis.set_xlabel("VMC step")
        axis.grid(True, alpha=0.22, linewidth=0.6)
        axis.axhline(-0.5, color="0.45", linewidth=0.7, linestyle=":")
    axes[0].set_ylabel("Energy per site")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    for extension in ("pdf", "svg", "png"):
        kwargs = {"dpi": 600} if extension == "png" else {}
        fig.savefig(
            FIGURES / f"figure-01-energy-vs-step.{extension}",
            bbox_inches="tight",
            **kwargs,
        )
    plt.close(fig)


def plot_timing(pairs):
    families = [pair["family"] for pair in pairs]
    x = np.arange(len(families), dtype=np.float64)
    width = 0.36
    baseline_total = np.asarray(
        [pair["baseline_summary"]["training_seconds"] for pair in pairs]
    )
    mod_total = np.asarray(
        [pair["mod_summary"]["training_seconds"] for pair in pairs]
    )
    baseline_step = np.asarray(
        [pair["baseline_summary"]["post_trace_median_step_seconds"] for pair in pairs]
    )
    mod_step = np.asarray(
        [pair["mod_summary"]["post_trace_median_step_seconds"] for pair in pairs]
    )

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5))
    for axis, baseline, mod, ylabel in (
        (axes[0], baseline_total, mod_total, "Summed step time (s)"),
        (axes[1], baseline_step, mod_step, "Median step time after trace (s)"),
    ):
        baseline_bars = axis.bar(
            x - width / 2,
            baseline,
            width,
            label="Softmax",
            color=BLUE,
            edgecolor="black",
            linewidth=0.5,
        )
        mod_bars = axis.bar(
            x + width / 2,
            mod,
            width,
            label="Exact MOD",
            color=ORANGE,
            hatch="//",
            edgecolor="black",
            linewidth=0.5,
        )
        axis.set_xticks(x, families, rotation=15, ha="right")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.22, linewidth=0.6)
        axis.bar_label(baseline_bars, fmt="%.2f", fontsize=7, padding=2)
        axis.bar_label(mod_bars, fmt="%.2f", fontsize=7, padding=2)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    for extension in ("pdf", "svg", "png"):
        kwargs = {"dpi": 600} if extension == "png" else {}
        fig.savefig(
            FIGURES / f"figure-02-training-time.{extension}",
            bbox_inches="tight",
            **kwargs,
        )
    plt.close(fig)


def write_numeric_summary(pairs):
    rows = []
    for pair in pairs:
        baseline = pair["baseline_summary"]
        mod = pair["mod_summary"]
        delta = (
            mod["last_10_mean_energy_per_site"]
            - baseline["last_10_mean_energy_per_site"]
        )
        rows.append(
            {
                "family": pair["family"],
                "parameters": pair["parameters"],
                "seed_count_per_variant": 1,
                "softmax_last10_energy_per_site": baseline[
                    "last_10_mean_energy_per_site"
                ],
                "mod_last10_energy_per_site": mod[
                    "last_10_mean_energy_per_site"
                ],
                "mod_minus_softmax_last10_per_site": delta,
                "softmax_final_energy_per_site": baseline["final_energy_per_site"],
                "mod_final_energy_per_site": mod["final_energy_per_site"],
                "softmax_best_energy_per_site": baseline["best_energy_per_site"],
                "mod_best_energy_per_site": mod["best_energy_per_site"],
                "softmax_last50_energy_std_per_site": baseline[
                    "last_50_energy_std_per_site"
                ],
                "mod_last50_energy_std_per_site": mod[
                    "last_50_energy_std_per_site"
                ],
                "softmax_training_seconds": baseline["training_seconds"],
                "mod_training_seconds": mod["training_seconds"],
                "mod_over_softmax_time_ratio": (
                    mod["training_seconds"] / baseline["training_seconds"]
                ),
                "softmax_post_trace_median_step_seconds": baseline[
                    "post_trace_median_step_seconds"
                ],
                "mod_post_trace_median_step_seconds": mod[
                    "post_trace_median_step_seconds"
                ],
                "descriptive_outcome": "MOD worse" if delta > 0 else "MOD better",
            }
        )

    with (OUTPUT / "numeric-summary.json").open("w") as handle:
        json.dump(rows, handle, indent=2)
    with (OUTPUT / "numeric-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def markdown_table(rows):
    lines = [
        "| Family | Softmax last-10 E/site | MOD last-10 E/site | MOD - Softmax | Softmax time | MOD time | Time ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {family} | {soft:.6f} | {mod:.6f} | {delta:+.6f} | "
            "{soft_time:.2f} s | {mod_time:.2f} s | {ratio:.3f}x |".format(
                family=row["family"],
                soft=row["softmax_last10_energy_per_site"],
                mod=row["mod_last10_energy_per_site"],
                delta=row["mod_minus_softmax_last10_per_site"],
                soft_time=row["softmax_training_seconds"],
                mod_time=row["mod_training_seconds"],
                ratio=row["mod_over_softmax_time_ratio"],
            )
        )
    return "\n".join(lines)


def write_reports(rows, manifest):
    table = markdown_table(rows)
    report = f"""# Exact-MOD comparison analysis

## Analysis question

Under each model's frozen L=10, 100-sample, 500-step, seed-101 Adam protocol,
does replacing only the two-class softmax conditional with the exact square-
modulus rule improve energy per site or training time?

## Evidence boundary

The attached paper (DOI `10.1103/t2cg-kr7y`) establishes that MOD removes
softmax's exponential suppression in ensembles of randomly initialized
autoregressive states. Its VMC statement is preliminary, SR-based,
initialization-dependent, and explicitly model-dependent. These local tests use
2D complex NQS models, Glorot-derived initialization, and Adam, so they are
model-specific transfer tests rather than a paper reproduction.

## Validated design

- Each MOD arm changes only `softmax(r)` to `r^2 / sum_k r_k^2`.
- No denominator epsilon, floor, clamp, NaN repair, mixture, retry, or fallback.
- Each parent and MOD trajectory contains exactly 500 finite rows.
- Parent artifacts were SHA-256 verified before comparison.
- Primary metric: mean energy per site over rows 491-500; lower is better.
- Unit of analysis: independent seeded run; `n=1` per variant.
- Training rows are autocorrelated observations, not statistical replicates.

## Exact descriptive results

{table}

Positive `MOD - Softmax` means MOD is worse. All three values are positive.
The degradation is largest for Moss H70 and base Option 5 and smaller, but still
material, for the best bare TKAN.

## Figure interpretation

### Figure 1: energy versus VMC step

- **Purpose:** determine whether MOD improves the optimization trajectory of
  each frozen parent.
- **Observation:** MOD finishes above its softmax parent in every panel. Base
  Option 5 repeatedly returns to the approximately `-0.5/site` region; Moss MOD
  remains far above Moss softmax; best-bare MOD descends further but does not
  recover its parent endpoint within 500 steps.
- **Interpretation:** under the unchanged Adam `5e-4` protocol, broader MOD
  support/scale invariance does not translate into lower finite-budget energy.
- **Implication:** do not promote exact MOD as a drop-in performance
  improvement for these models.

### Figure 2: measured training time

- **Purpose:** compare the requested compute cost within each parent/MOD pair.
- **Observation:** MOD changes runtime only modestly; the architecture and
  TensorFlow environment dominate the cross-family timing differences.
- **Interpretation:** the negative energy outcome is not explained by a
  substantial loss of step throughput.
- **Implication:** any next MOD study should target optimization geometry, not
  runtime engineering.

## Claim candidates

- Claim:
  - Source evidence: three paired one-seed 500-step trajectories.
  - Allowed wording: "Exact MOD did not improve the last-10 training energy for
    Moss H70, base Option 5, or the best bare TKAN under the frozen Adam
    protocol."
  - Forbidden stronger wording: "MOD is generally worse than softmax for NQS."
  - Uncertainty: one seed, training-batch metric, no independent final
    evaluation, and no SR or initialization-width sweep.
  - Next check: if MOD is retained, test probability-head gain, learning rate,
    regularized MinSR/SR, and sample count one factor at a time over multiple
    seeds.
  - Decision: keep as a bounded negative screening result.

- Claim:
  - Source evidence: summed per-step timing and post-trace median timing.
  - Allowed wording: "Exact MOD had similar order-of-magnitude training cost to
    softmax within each architecture."
  - Forbidden stronger wording: "MOD has no runtime overhead on all hardware."
  - Uncertainty: one host, one run, two TensorFlow environments.
  - Next check: repeat timing only if the numerical method advances.
  - Decision: keep as descriptive.
"""
    (OUTPUT / "analysis-report.md").write_text(report)

    stats = f"""# Statistical appendix

## Metric and direction

Primary metric: arithmetic mean of `energy_per_site` for training rows 491-500.
Lower is better. Timing is the sum of the 500 recorded `step_seconds` values;
the post-trace statistic excludes row 1 and reports the median.

## Descriptive results

{table}

## Inferential status

- Independent run count: `n=1` per model/probability-map cell.
- Confidence intervals: not estimable from one seed.
- Significance tests: not valid and not performed.
- Effect sizes across seeds: not estimable.
- Multiple-comparison correction: not applicable because no inferential tests
  were performed.
- The 500 training rows are serially dependent and were not treated as 500
  replicates.

## Integrity checks

- Six training CSVs contain exactly 500 sequential rows.
- All required numeric columns are finite.
- All three MOD protocols declare the exact equation and no epsilon/clipping.
- Softmax parent files match their locked SHA-256 values.
- Result summaries reproduce the CSV-derived first, final, best, last-10,
  last-20, and summed-time values to absolute tolerance `1e-9`.

## Fallacy scan

- Pseudoreplication: blocked by using seeded runs, not steps, as units.
- Causal overreach: bounded to the exact output-map change under this protocol.
- Best-run selection: primary conclusions use last-10 endpoints, not isolated
  minima.
- Generalization: blocked beyond these models, seed, optimizer, and budget.
- Paper-transfer overreach: blocked because the paper's preliminary VMC route
  used SR and selected Gaussian-initialization regimes.
"""
    (OUTPUT / "stats-appendix.md").write_text(stats)

    catalog = """# Figure catalog

## figure-01-energy-vs-step

- Files: `figures/figure-01-energy-vs-step.pdf`, `.svg`, `.png`
- Purpose: paired softmax-versus-exact-MOD optimization dynamics.
- Data: six validated 500-row training CSVs.
- Display: faint raw rows plus a 10-step trailing arithmetic mean; no uncertainty
  ribbon because each curve is one seed.
- Caption requirements: state L=10, 100 samples/update, 500 Adam updates,
  seed 101, and that rows are training-batch estimates.
- Key observation: all MOD curves finish above their paired softmax parents.
- Caveat: trajectories are stochastic and autocorrelated.

## figure-02-training-time

- Files: `figures/figure-02-training-time.pdf`, `.svg`, `.png`
- Purpose: compare summed step time and post-trace median step time.
- Data: recorded `step_seconds` for all six complete runs.
- Display: paired colorblind-safe bars; no error bars because `n=1`.
- Caption requirements: identify the two TensorFlow environments and single-host
  measurement.
- Key observation: MOD runtime is close to its parent within each architecture.
- Caveat: cross-family time includes architecture and environment differences.
"""
    (OUTPUT / "figure-catalog.md").write_text(catalog)

    with (OUTPUT / "source-manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    pairs, manifest = load_pairs()
    rows = write_numeric_summary(pairs)
    plot_energy(pairs)
    plot_timing(pairs)
    write_reports(rows, manifest)
    print(markdown_table(rows))
    print(f"ANALYSIS_DONE output={OUTPUT}")


if __name__ == "__main__":
    main()
