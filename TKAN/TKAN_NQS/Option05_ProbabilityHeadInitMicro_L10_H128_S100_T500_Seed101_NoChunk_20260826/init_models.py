"""Micro-sweep of the probability-head initialization around the 0.12 winner."""

import importlib.util
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
PARENT = (
    PROJECT.parent
    / "Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
SPEC = importlib.util.spec_from_file_location(
    "probability_head_init_fine_parent", PARENT / "init_models.py"
)
PARENT_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PARENT_MODULE)
ScaledProbabilityHeadInitNQS = PARENT_MODULE.ScaledProbabilityHeadInitNQS


ARM_SCALES = {
    "eleven_hundredths_probability_head": 0.11,
    "eleven_and_half_hundredths_probability_head": 0.115,
}


def build_model(arm_id, lattice_size=10, units=128, seed=101):
    return ScaledProbabilityHeadInitNQS(
        lattice_size,
        units,
        seed,
        kernel_scale=ARM_SCALES[arm_id],
    )
