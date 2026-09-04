import ast
import re
from pathlib import Path

from plot_single import OPTION_IDS, TRAINING_COLUMNS


PROJECT = Path(__file__).resolve().parents[1]


def test_runner_cli_is_one_locked_option_and_has_no_evaluation_path():
    runner = PROJECT / "run_experiment.py"
    source = runner.read_text()
    ast.parse(source)
    assert 'parser.add_argument("--option", choices=OPTION_IDS, required=True)' in source
    assert 'parser.add_argument("--output-root", type=Path, required=True)' in source
    assert "ExperimentalSnakeTKANNQS" in source
    assert "STEPS" in source and "TRAIN_SAMPLES" in source
    forbidden = (
        "evaluate.py",
        "evaluation_samples",
        "EVALUATION_SAMPLES",
        "final_evaluation",
        "evaluate_model",
    )
    assert all(token not in source for token in forbidden)
    assert '"evaluation_performed": False' not in source


def test_launcher_is_strictly_serial_and_uses_exact_option_order():
    launcher = PROJECT / "scripts" / "run_all_sequential.sh"
    source = launcher.read_text()
    positions = [source.index(option_id) for option_id in OPTION_IDS]
    assert positions == sorted(positions)
    assert source.count("run_experiment.py") == 1
    assert source.count("plot_single.py") == 1
    assert source.index("run_experiment.py") < source.index("plot_single.py")
    assert "for option_id in" in source
    assert "done" in source

    forbidden_parallel_tokens = ("parallel", "xargs", "nohup", "Popen", "subprocess")
    assert all(token not in source for token in forbidden_parallel_tokens)
    background_operator = re.compile(r"(^|[;\s])&([;\s]|$)")
    assert background_operator.search(source) is None


def test_training_csv_and_completion_contract_are_exact():
    assert TRAINING_COLUMNS == (
        "step",
        "energy_per_site",
        "energy_std_per_site",
        "energy_imaginary_per_site",
        "loss",
        "mean_log_probability",
        "learning_rate",
        "step_seconds",
    )
    plot_source = (PROJECT / "plot_single.py").read_text()
    assert "len(rows) != 200" in plot_source
    assert "list(range(1, 201))" in plot_source
    assert 'checkpoint_dir / "model.index"' in plot_source
    assert 'checkpoint_dir.glob("model.data-*")' in plot_source
    assert '"benchmark_line": None' in plot_source


def test_combined_analysis_requires_all_seven_completed_arms():
    source = (PROJECT / "analyze_results.py").read_text()
    tree = ast.parse(source)
    assert tree is not None
    assert "for option in OPTION_IDS" in source
    assert "load_completed_run(option, run_root)" in source
    assert "inferential_statistics" in source
    assert '"inferential_statistics": False' in source
