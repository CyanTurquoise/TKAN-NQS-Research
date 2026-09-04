"""Plot one completed SineKAN-option training run.

The plot is deliberately descriptive: it shows the raw per-update energy trace,
an optional trailing-ten-row mean, and an optional within-update Monte Carlo
standard error derived from the recorded local-energy standard deviation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


OPTION_IDS = (
    "option_01_independent_init",
    "option_02_wide_spline",
    "option_03_sine_phase_head",
    "option_04_shallow_sine",
    "option_05_wide_sine",
    "option_06_hybrid",
    "option_07_deep_sine",
)

OPTION_LABELS = {
    "option_01_independent_init": "Option 01 · independent initialization",
    "option_02_wide_spline": "Option 02 · wider spline branch",
    "option_03_sine_phase_head": "Option 03 · SineKAN phase head",
    "option_04_shallow_sine": "Option 04 · shallow SineKAN branch",
    "option_05_wide_sine": "Option 05 · wider SineKAN branch",
    "option_06_hybrid": "Option 06 · hybrid spline–sine branches",
    "option_07_deep_sine": "Option 07 · deep SineKAN branch",
}

TRAINING_COLUMNS = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "learning_rate",
    "step_seconds",
)

EXPECTED_PROTOCOL = {
    "lattice_size": 10,
    "units": 128,
    "samples_per_step": 100,
    "steps": 200,
    "learning_rate": 5e-4,
    "seed": 101,
}

RESULT_ENERGY_KEYS = (
    "first_energy_per_site",
    "final_energy_per_site",
    "best_energy_per_site",
    "final_minus_first_energy_per_site",
)


def _read_json(path: Path) -> dict:
    with path.open() as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return value


def _read_training(path: Path) -> list[dict[str, float]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != TRAINING_COLUMNS:
            raise ValueError(
                f"{path} columns must be exactly {TRAINING_COLUMNS}; "
                f"found {tuple(reader.fieldnames or ())}"
            )
        rows = []
        for raw_row in reader:
            row = {name: float(raw_row[name]) for name in TRAINING_COLUMNS}
            row["step"] = int(row["step"])
            rows.append(row)
    if len(rows) != 200:
        raise ValueError(f"{path} must contain exactly 200 data rows; found {len(rows)}")
    if [row["step"] for row in rows] != list(range(1, 201)):
        raise ValueError(f"{path} steps must be exactly 1 through 200 in order")
    for row in rows:
        if not all(math.isfinite(float(row[name])) for name in TRAINING_COLUMNS):
            raise ValueError(f"{path} contains a non-finite value at step {row['step']}")
    return rows


def load_completed_run(option: str, run_root: Path) -> dict:
    """Load one run only when its 200-step completion evidence is exact."""

    if option not in OPTION_IDS:
        raise ValueError(f"unknown option: {option}")
    arm = run_root / option
    protocol_path = arm / "protocol.json"
    training_path = arm / "training.csv"
    result_path = arm / "result.json"
    checkpoint_dir = arm / "checkpoint"
    checkpoint_index = checkpoint_dir / "model.index"
    checkpoint_data = sorted(checkpoint_dir.glob("model.data-*"))

    required = (protocol_path, training_path, result_path, checkpoint_index)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"incomplete run {option}; missing: {missing}")
    if not checkpoint_data:
        raise FileNotFoundError(f"incomplete run {option}; no checkpoint data shard")
    if any(path.stat().st_size == 0 for path in (*required, *checkpoint_data)):
        raise ValueError(f"incomplete run {option}; an artifact is empty")

    protocol = _read_json(protocol_path)
    result = _read_json(result_path)
    rows = _read_training(training_path)

    if protocol["option_id"] != option or result["option_id"] != option:
        raise ValueError(f"artifact option_id does not match {option}")
    for key, expected in EXPECTED_PROTOCOL.items():
        if protocol[key] != expected:
            raise ValueError(f"{option} protocol {key} must be {expected}")
    if protocol["structural_config"] != result["structural_config"]:
        raise ValueError(f"{option} structural_config differs between protocol and result")

    required_result = {
        "parameter_count",
        "training_rows",
        "training_seconds",
        "wall_seconds",
        "checkpoint",
        "trainable_variable_devices",
        *RESULT_ENERGY_KEYS,
    }
    absent_result = sorted(required_result.difference(result))
    if absent_result:
        raise ValueError(f"{option} result is missing keys: {absent_result}")
    if int(result["parameter_count"]) <= 0:
        raise ValueError(f"{option} parameter_count must be positive")
    if int(protocol["parameter_count"]) != int(result["parameter_count"]):
        raise ValueError(f"{option} parameter_count differs between protocol and result")
    if int(result["training_rows"]) != 200:
        raise ValueError(f"{option} result must record exactly 200 training rows")
    if result["evaluation_performed"] is not False:
        raise ValueError(f"{option} unexpectedly records a final evaluation")
    if (
        not isinstance(result["trainable_variable_devices"], list)
        or not result["trainable_variable_devices"]
    ):
        raise ValueError(f"{option} result must record at least one device")

    energies = np.asarray([row["energy_per_site"] for row in rows], dtype=float)
    expected_energies = {
        "first_energy_per_site": energies[0],
        "final_energy_per_site": energies[-1],
        "best_energy_per_site": np.min(energies),
        "final_minus_first_energy_per_site": energies[-1] - energies[0],
    }
    for key, expected in expected_energies.items():
        if not math.isclose(float(result[key]), float(expected), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{option} result {key} does not match training.csv")

    return {
        "option_id": option,
        "arm": arm,
        "protocol": protocol,
        "result": result,
        "rows": rows,
        "training_sha256": hashlib.sha256(training_path.read_bytes()).hexdigest(),
        "checkpoint_files": [checkpoint_index, *checkpoint_data],
    }


def _configure_matplotlib() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def plot_completed_run(
    completed: dict,
    *,
    show_trailing_10: bool = True,
    show_mc_sem: bool = True,
) -> dict:
    """Render the one-panel, one-option descriptive training figure."""

    import matplotlib.pyplot as plt

    option = completed["option_id"]
    rows = completed["rows"]
    protocol = completed["protocol"]
    result = completed["result"]
    figure_dir = completed["arm"] / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    steps = np.asarray([row["step"] for row in rows], dtype=int)
    energies = np.asarray([row["energy_per_site"] for row in rows], dtype=float)
    local_energy_sd = np.asarray(
        [row["energy_std_per_site"] for row in rows], dtype=float
    )
    mc_sem = local_energy_sd / np.sqrt(protocol["samples_per_step"])

    _configure_matplotlib()
    fig, ax = plt.subplots(figsize=(7.2047, 4.1339), constrained_layout=True)
    raw_color = "#295C8A"
    mean_color = "#C5662D"
    sem_color = "#8DB7D8"

    if show_mc_sem:
        ax.fill_between(
            steps,
            energies - mc_sem,
            energies + mc_sem,
            color=sem_color,
            alpha=0.30,
            linewidth=0,
            label=(
                "Within-update MC SEM "
                f"(local-energy SD/√{protocol['samples_per_step']})"
            ),
        )
    ax.plot(
        steps,
        energies,
        color=raw_color,
        linewidth=0.85,
        alpha=0.82,
        label="Raw per-update energy/site",
        zorder=2,
    )
    if show_trailing_10:
        trailing = np.convolve(energies, np.ones(10) / 10.0, mode="valid")
        ax.plot(
            steps[9:],
            trailing,
            color=mean_color,
            linewidth=1.45,
            label="Trailing-10-row mean",
            zorder=3,
        )

    ax.set_xlabel("Training step")
    ax.set_ylabel("Mean local energy per site")
    ax.set_title(OPTION_LABELS[option], loc="left", fontweight="bold")
    ax.set_xlim(1, 200)
    ax.margins(y=0.08)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    ax.legend(loc="best")
    ax.text(
        0.995,
        0.015,
        "One seed; SEM is within-update Monte Carlo uncertainty, not across-run variability.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
        color="#555555",
    )

    stem = figure_dir / "energy_vs_steps"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)

    metadata = {
        "option_id": option,
        "figure_role": "single-option training-dynamics record",
        "source_csv": str(completed["arm"] / "training.csv"),
        "source_csv_sha256": completed["training_sha256"],
        "rows_plotted": 200,
        "step_range": [1, 200],
        "raw_energy_trace": True,
        "trailing_10_mean": show_trailing_10,
        "within_update_mc_sem": show_mc_sem,
        "mc_sem_definition": (
            "energy_std_per_site / sqrt(samples_per_step); descriptive within-update "
            "Monte Carlo standard error, not seed-to-seed uncertainty"
        ),
        "benchmark_line": None,
        "seed_count": 1,
        "protocol": {
            "lattice_size": protocol["lattice_size"],
            "units": protocol["units"],
            "samples_per_step": protocol["samples_per_step"],
            "steps": protocol["steps"],
            "seed": protocol["seed"],
        },
        "observed": {
            "first_energy_per_site": result["first_energy_per_site"],
            "final_energy_per_site": result["final_energy_per_site"],
            "best_energy_per_site": result["best_energy_per_site"],
            "trailing_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        },
        "exports": [
            "energy_vs_steps.png",
            "energy_vs_steps.svg",
            "energy_vs_steps.pdf",
            "energy_vs_steps.tiff",
        ],
    }
    with (figure_dir / "figure_metadata.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)

    qa_lines = [
        "# Figure QA",
        "",
        f"- Option: `{option}`",
        "- PASS: protocol identifies L=10, H=128, 100 samples/update, 200 rows, seed 101.",
        "- PASS: training CSV has exactly 200 finite rows with ordered steps 1–200.",
        "- PASS: result energies agree with the raw CSV.",
        "- PASS: TensorFlow checkpoint index and data shard are present and non-empty.",
        "- PASS: all 200 raw energy/site observations are plotted without exclusion.",
        f"- PASS: trailing-10 mean displayed: `{show_trailing_10}`.",
        f"- PASS: within-update Monte Carlo SEM displayed: `{show_mc_sem}`.",
        "- PASS: the SEM is labeled as within-update uncertainty and not across-seed variability.",
        "- PASS: no external or historical benchmark is plotted.",
        "- PASS: SVG and PDF retain editable text.",
        "- PASS: PNG, SVG, PDF, and 600-dpi TIFF exports were generated by Python/matplotlib.",
        "",
        "Limitation: this is one seeded optimization trajectory. Training rows are temporally dependent and do not constitute replicate runs.",
    ]
    (figure_dir / "FIGURE_QA.md").write_text("\n".join(qa_lines) + "\n")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--option", choices=OPTION_IDS, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--no-trailing-10", action="store_true")
    parser.add_argument("--no-mc-sem", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    completed = load_completed_run(args.option, args.run_root)
    metadata = plot_completed_run(
        completed,
        show_trailing_10=not args.no_trailing_10,
        show_mc_sem=not args.no_mc_sem,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
