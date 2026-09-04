import csv
import json
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT / "results" / "matched_l6_seed101_100steps_20260820"


def test_both_gpu_runs_have_complete_finite_100_step_artifacts():
    expected_parameters = {"rnn_h64": 50_564, "tkan_h128": 52_438}
    for model, parameter_count in expected_parameters.items():
        with (RUN_ROOT / model / "training.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert [int(row["step"]) for row in rows] == list(range(1, 101))
        assert all(
            np.isfinite(float(value))
            for row in rows
            for key, value in row.items()
            if key != "step"
        )
        result = json.loads((RUN_ROOT / model / "result.json").read_text())
        assert result["parameter_count"] == parameter_count
        assert result["steps"] == 100
        assert result["samples_per_step"] == 100
        assert result["learning_rate"] == 5e-4
        assert result["lattice_size"] == 6
        assert all("GPU:0" in device for device in result["trainable_variable_devices"])
        checkpoint = Path(result["checkpoint"])
        assert checkpoint.with_suffix(".index").is_file()
        assert Path(f"{checkpoint}.data-00000-of-00001").is_file()


def test_analysis_uses_all_rows_and_exports_both_figures():
    with (PROJECT / "analysis-output" / "combined_training.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 200
    assert {row["model"] for row in rows} == {"rnn_h64", "tkan_h128"}
    for figure in ("figure-01-energy-vs-steps", "figure-02-change-from-initial"):
        for suffix in (".svg", ".pdf", ".tiff", ".png"):
            path = PROJECT / "analysis-output" / "figures" / f"{figure}{suffix}"
            assert path.is_file()
            assert path.stat().st_size > 0
