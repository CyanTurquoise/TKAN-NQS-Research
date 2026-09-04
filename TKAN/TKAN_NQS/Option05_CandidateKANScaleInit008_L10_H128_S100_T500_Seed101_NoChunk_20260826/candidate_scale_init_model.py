"""Warm-start only the current winner's candidate-KAN scalar at 0.08."""

import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
PARENT_SOURCE = (
    PROJECT.parent
    / "Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
sys.path.insert(0, str(PARENT_SOURCE))
from forget_bias_model import HalfForgetBiasInitNQS  # noqa: E402
sys.path.pop(0)


CANDIDATE_KAN_SCALE_INITIAL_VALUE = 0.08


class CandidateKANScaleInit008NQS(HalfForgetBiasInitNQS):
    """The half-forget-bias winner with only candidate_kan_scale warm-started."""

    def __init__(self, lattice_size, units=128, seed=101):
        super().__init__(
            lattice_size=lattice_size,
            units=units,
            seed=seed,
        )
        self.cell.candidate_kan_scale.assign(
            CANDIDATE_KAN_SCALE_INITIAL_VALUE
        )


def build_model(lattice_size=10, units=128, seed=101):
    return CandidateKANScaleInit008NQS(
        lattice_size=lattice_size,
        units=units,
        seed=seed,
    )
