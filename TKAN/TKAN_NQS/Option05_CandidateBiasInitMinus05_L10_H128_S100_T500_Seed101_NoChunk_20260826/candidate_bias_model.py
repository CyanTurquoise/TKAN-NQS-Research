"""Set only the packed main candidate-bias block to -0.5 initially."""

import sys
from pathlib import Path

import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
PARENT_SOURCE = (
    PROJECT.parent
    / "Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
sys.path.insert(0, str(PARENT_SOURCE))
from forget_bias_model import HalfForgetBiasInitNQS  # noqa: E402
sys.path.pop(0)


CANDIDATE_BIAS_INITIAL_VALUE = -0.5


class CandidateBiasInitMinus05NQS(HalfForgetBiasInitNQS):
    """The half-forget-bias winner with only candidate bias changed."""

    def __init__(self, lattice_size, units=128, seed=101):
        super().__init__(lattice_size=lattice_size, units=units, seed=seed)
        bias = self.cell.bias
        bias.assign(
            tf.concat(
                (
                    bias[: 2 * units],
                    tf.fill(
                        (units,),
                        tf.cast(CANDIDATE_BIAS_INITIAL_VALUE, bias.dtype),
                    ),
                ),
                axis=0,
            )
        )


def build_model(lattice_size=10, units=128, seed=101):
    return CandidateBiasInitMinus05NQS(lattice_size, units, seed)
