import csv
import json
import math
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
RUN = (
    PROJECT
    / "results/position_xy_l10_h128_s100_t200_seed101_20260824"
    / "option_05_position_xy"
)
ANALYSIS = PROJECT / "analysis-output"


def test_completed_position_run_and_analysis_bundle():
    with (RUN / "training.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 200
    assert [int(row["step"]) for row in rows] == list(range(1, 201))
    assert all(
        math.isfinite(float(value))
        for row in rows
        for key, value in row.items()
        if key != "step"
    )

    result = json.loads((RUN / "result.json").read_text())
    assert result["training_rows"] == 200
    assert result["parameter_count"] == 58_636
    assert result["evaluation_performed"] is False
    assert result["local_energy_batching"] == "all_samples_all_bonds"
    assert result["connected_configurations_per_update"] == 20_000
    assert any("GPU:0" in device for device in result["trainable_variable_devices"])
    assert math.isclose(result["final_energy_per_site"], -0.47256404876708985)
    assert math.isclose(result["best_energy_per_site"], -0.4736075210571289)
    assert math.isclose(
        result["trailing_10_mean_energy_per_site"],
        -0.4665431556701661,
    )

    assert (RUN / "checkpoint/model.index").is_file()
    assert list((RUN / "checkpoint").glob("model.data-*"))
    assert (RUN / "run.log").is_file()

    required_analysis = (
        "analysis-report.md",
        "stats-appendix.md",
        "figure-catalog.md",
        "comparison-summary.csv",
        "combined-training.csv",
        "comparison.json",
        "FIGURE_CONTRACT.md",
        "FIGURE_QA.md",
    )
    assert all((ANALYSIS / name).is_file() for name in required_analysis)
    figure_files = list((ANALYSIS / "figures").iterdir())
    assert len(figure_files) == 8
    assert all(path.stat().st_size > 0 for path in figure_files)
