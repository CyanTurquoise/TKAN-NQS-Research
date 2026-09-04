"""Create a descriptive, one-seed analysis after all seven runs complete."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from plot_single import OPTION_IDS, OPTION_LABELS, TRAINING_COLUMNS, load_completed_run


PROJECT = Path(__file__).resolve().parent
ANALYSIS_OUTPUT = PROJECT / "analysis-output"
FIGURE_EXPORTS = (
    "energy_vs_steps.png",
    "energy_vs_steps.svg",
    "energy_vs_steps.pdf",
    "energy_vs_steps.tiff",
    "figure_metadata.json",
    "FIGURE_QA.md",
)


def _require_all_completed(run_root: Path) -> list[dict]:
    completed = [load_completed_run(option, run_root) for option in OPTION_IDS]
    for run in completed:
        figure_dir = run["arm"] / "figures"
        missing = [name for name in FIGURE_EXPORTS if not (figure_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{run['option_id']} is complete but its figure bundle is missing: {missing}"
            )
    return completed


def _summary_row(run: dict) -> dict:
    rows = run["rows"]
    result = run["result"]
    protocol = run["protocol"]
    energy = np.asarray([row["energy_per_site"] for row in rows], dtype=float)
    energy_sd = np.asarray([row["energy_std_per_site"] for row in rows], dtype=float)
    seconds = np.asarray([row["step_seconds"] for row in rows], dtype=float)
    return {
        "option_id": run["option_id"],
        "parameter_count": int(result["parameter_count"]),
        "seed_count": 1,
        "training_rows": len(rows),
        "first_energy_per_site": energy[0],
        "final_energy_per_site": energy[-1],
        "best_energy_per_site": np.min(energy),
        "final_minus_first_energy_per_site": energy[-1] - energy[0],
        "trailing_10_mean_energy_per_site": np.mean(energy[-10:]),
        "trailing_10_sd_across_rows": np.std(energy[-10:], ddof=0),
        "final_within_update_mc_sem": energy_sd[-1]
        / np.sqrt(protocol["samples_per_step"]),
        "mean_within_update_mc_sem": np.mean(energy_sd)
        / np.sqrt(protocol["samples_per_step"]),
        "mean_step_seconds": np.mean(seconds),
        "training_seconds": float(result["training_seconds"]),
        "wall_seconds": float(result["wall_seconds"]),
    }


def _write_numeric_summary(path: Path, summaries: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


def _write_combined_training(path: Path, completed: list[dict]) -> None:
    fieldnames = ("option_id", *TRAINING_COLUMNS)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for run in completed:
            for row in run["rows"]:
                writer.writerow({"option_id": run["option_id"], **row})


def _write_analysis_report(path: Path, summaries: list[dict]) -> None:
    by_final = sorted(summaries, key=lambda row: row["final_energy_per_site"])
    by_best = sorted(summaries, key=lambda row: row["best_energy_per_site"])
    by_change = sorted(summaries, key=lambda row: row["final_minus_first_energy_per_site"])
    final_leader = by_final[0]
    best_leader = by_best[0]
    change_leader = by_change[0]

    table = [
        "| Option | Parameters | First E/site | Final E/site | Best E/site | Last-10 mean | Final-first |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        table.append(
            "| {option} | {parameters:,} | {first:.8f} | {final:.8f} | "
            "{best:.8f} | {last:.8f} | {change:+.8f} |".format(
                option=row["option_id"],
                parameters=row["parameter_count"],
                first=row["first_energy_per_site"],
                final=row["final_energy_per_site"],
                best=row["best_energy_per_site"],
                last=row["trailing_10_mean_energy_per_site"],
                change=row["final_minus_first_energy_per_site"],
            )
        )

    text = [
        "# Descriptive analysis of seven TKAN_NQS options",
        "",
        "## Analysis question",
        "",
        "Under the locked L=10, H=128, 100-samples/update, 200-row, seed-101 Heisenberg protocol, what training trajectories were observed for the seven prespecified structural options?",
        "",
        "## Evidence boundary",
        "",
        "There is exactly one seed per option. The 200 rows within a trajectory are temporally dependent optimization observations, not independent replicates. This report is descriptive only: it contains no significance test, confidence interval across runs, or architecture-wide superiority claim.",
        "",
        "## Numeric summary",
        "",
        *table,
        "",
        "## Observed one-seed comparisons",
        "",
        f"- Lowest row-200 energy: `{final_leader['option_id']}` ({final_leader['final_energy_per_site']:.8f}/site).",
        f"- Lowest energy observed anywhere in the 200 rows: `{best_leader['option_id']}` ({best_leader['best_energy_per_site']:.8f}/site).",
        f"- Largest observed decrease from row 1 to row 200: `{change_leader['option_id']}` ({change_leader['final_minus_first_energy_per_site']:+.8f}/site).",
        "- These three descriptive criteria need not select the same option and none estimates seed-to-seed robustness.",
        "",
        "## Claim candidates",
        "",
        "- Claim:",
        "  - Source evidence: the 1,400 raw rows in `combined_training.csv` and the seven completed checkpoints.",
        "  - Allowed wording: \"In seed 101 under the locked 200-row protocol, option X reached the lowest observed final (or best) energy.\"",
        "  - Forbidden stronger wording: \"Option X significantly outperforms the other architectures\" or \"Option X is generally better.\"",
        "  - Uncertainty: initialization and Monte Carlo variation were not replicated across seeds.",
        "  - Next check: repeat the locked protocol over multiple predeclared seeds and compare seed-level endpoints.",
        "  - Decision: keep only as a bounded one-seed observation.",
        "",
        "## Interpretation",
        "",
        "The figures answer whether each option moves away from its initialization during this finite optimization budget. They do not establish convergence, ground-state accuracy, or a general architectural ranking. The next decision should use both endpoint quality and trajectory behavior to select a small number of options for a multi-seed test.",
    ]
    path.write_text("\n".join(text) + "\n")


def _write_stats_appendix(path: Path, summaries: list[dict]) -> None:
    lines = [
        "# Statistical appendix",
        "",
        "## Design and unit of analysis",
        "",
        "- Models/options: 7 prespecified structural options.",
        "- Independent run count: one seed (`101`) per option.",
        "- Training observations: 200 ordered rows per option, 1,400 rows total.",
        "- Samples per update: 100.",
        "- Primary recorded metric: mean local energy per site; lower is better.",
        "- Repeated rows from one optimizer trajectory are autocorrelated and are not treated as independent experimental units.",
        "",
        "## Reported descriptive quantities",
        "",
        "- First, row-200, minimum, and row-200 minus row-1 energy per site.",
        "- Trailing-10-row mean and population SD across those ten temporally ordered rows.",
        "- Within-update Monte Carlo SEM, computed as `energy_std_per_site / sqrt(100)`.",
        "- Mean step time and total recorded training time.",
        "",
        "The trailing-10 SD describes short-window trajectory fluctuation; it is not seed variability. The Monte Carlo SEM describes the sampled local-energy mean within one update; it is not a confidence interval for an option's expected training performance.",
        "",
        "## Inferential-statistics boundary",
        "",
        "No null-hypothesis test, p-value, standardized effect size, multiple-comparison correction, or across-seed confidence interval was computed. With one seed per option, those quantities would not have the requested independent replication unit.",
        "",
        "## Exact descriptive rows",
        "",
        "| Option | Last-10 SD across rows | Final within-update MC SEM | Mean step seconds |",
        "|---|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['option_id']} | {row['trailing_10_sd_across_rows']:.8f} | "
            f"{row['final_within_update_mc_sem']:.8f} | {row['mean_step_seconds']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Required next evidence",
            "",
            "Use multiple predeclared seeds with the same protocol and treat the seed-level endpoint or predeclared tail summary as the comparison unit before making general performance claims.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def _write_figure_catalog(path: Path, completed: list[dict]) -> None:
    lines = [
        "# Figure catalog",
        "",
        "All figures are single-option training-dynamics records. No benchmark line or cross-option uncertainty is added.",
        "",
    ]
    for run in completed:
        option = run["option_id"]
        metadata = json.loads(
            (run["arm"] / "figures" / "figure_metadata.json").read_text()
        )
        observed = metadata["observed"]
        lines.extend(
            [
                f"## {OPTION_LABELS[option]}",
                "",
                f"- Files: `{option}/figures/energy_vs_steps.png|svg|pdf|tiff`",
                f"- Purpose: document all 200 raw energy/site observations for `{option}`.",
                f"- Data source: `{option}/training.csv` (SHA-256 `{metadata['source_csv_sha256']}`).",
                "- Caption requirements: state L=10, H=128, 100 samples/update, 200 rows, seed 101; define the optional trailing-10 line and within-update MC SEM.",
                f"- Key observation: first={observed['first_energy_per_site']:.8f}, final={observed['final_energy_per_site']:.8f}, best={observed['best_energy_per_site']:.8f} energy/site.",
                "- Interpretation checklist: inspect direction, transient instability, endpoint, and whether the best value is sustained near the end.",
                "- Caveat: one seed; temporal rows are not independent replicates; the SEM band is within-update only.",
                "",
            ]
        )
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    completed = _require_all_completed(args.run_root)
    summaries = [_summary_row(run) for run in completed]
    ANALYSIS_OUTPUT.mkdir(parents=True, exist_ok=True)
    _write_numeric_summary(ANALYSIS_OUTPUT / "numeric-summary.csv", summaries)
    _write_combined_training(ANALYSIS_OUTPUT / "combined_training.csv", completed)
    _write_analysis_report(ANALYSIS_OUTPUT / "analysis-report.md", summaries)
    _write_stats_appendix(ANALYSIS_OUTPUT / "stats-appendix.md", summaries)
    _write_figure_catalog(ANALYSIS_OUTPUT / "figure-catalog.md", completed)
    print(
        json.dumps(
            {
                "status": "complete",
                "seed_count_per_option": 1,
                "options": list(OPTION_IDS),
                "analysis_output": str(ANALYSIS_OUTPUT),
                "inferential_statistics": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
