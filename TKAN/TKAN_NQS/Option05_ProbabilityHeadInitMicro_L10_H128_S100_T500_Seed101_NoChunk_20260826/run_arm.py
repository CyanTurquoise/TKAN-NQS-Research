"""Reuse the locked full-batch runner for the initialization micro-sweep."""

import importlib.util
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
PARENT = (
    PROJECT.parent
    / "Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
SPEC = importlib.util.spec_from_file_location(
    "probability_head_init_fine_runner", PARENT / "run_arm.py"
)
PARENT_RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PARENT_RUNNER)

PARENT_RUNNER.SOURCE_ROLES.update(
    {
        "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/init_models.py": "immutable 0.12-scale parent model source",
        "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/protocol.py": "immutable 0.12-scale parent protocol",
        "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/run_arm.py": "immutable full-batch runner implementation",
        "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_probability_head_init_fine_l10_h128_s100_t500_seed101_no_chunk_20260826/twelve_hundredths_probability_head/training.csv": "locked 0.12-scale winner trajectory",
        "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_probability_head_init_fine_l10_h128_s100_t500_seed101_no_chunk_20260826/twelve_hundredths_probability_head/result.json": "locked 0.12-scale winner result",
    }
)
PARENT_RUNNER.EXPERIMENT_SOURCE_ROLES = {
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitMicro_L10_H128_S100_T500_Seed101_NoChunk_20260826/init_models.py": "executed initialization micro-sweep models",
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitMicro_L10_H128_S100_T500_Seed101_NoChunk_20260826/protocol.py": "executed locked micro-sweep protocol",
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitMicro_L10_H128_S100_T500_Seed101_NoChunk_20260826/run_arm.py": "executed runner entrypoint",
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitMicro_L10_H128_S100_T500_Seed101_NoChunk_20260826/LITERATURE_RATIONALE.md": "verified literature and transfer boundary",
}

HeisenbergHamiltonian = PARENT_RUNNER.HeisenbergHamiltonian
make_train_step = PARENT_RUNNER.make_train_step
verified_sources = PARENT_RUNNER.verified_sources


if __name__ == "__main__":
    PARENT_RUNNER.main()
