"""Change only the initial forget-gate bias of the 0.12 periodic winner."""

import sys
from pathlib import Path

import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
PARENT_SOURCE = (
    PROJECT.parent
    / "Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
sys.path.insert(0, str(PARENT_SOURCE))
from init_models import ScaledProbabilityHeadInitNQS  # noqa: E402
sys.path.pop(0)


PROBABILITY_KERNEL_SCALE = 0.12
FORGET_BIAS_INITIAL_VALUE = 0.5


class HalfForgetBiasInitNQS(ScaledProbabilityHeadInitNQS):
    """The current winner with only its middle gate-bias block changed."""

    def __init__(self, lattice_size, units=128, seed=101):
        super().__init__(
            lattice_size=lattice_size,
            units=units,
            seed=seed,
            kernel_scale=PROBABILITY_KERNEL_SCALE,
        )
        bias = self.cell.bias
        bias.assign(
            tf.concat(
                (
                    bias[:units],
                    tf.fill(
                        (units,),
                        tf.cast(FORGET_BIAS_INITIAL_VALUE, bias.dtype),
                    ),
                    bias[2 * units :],
                ),
                axis=0,
            )
        )


def build_model(lattice_size=10, units=128, seed=101):
    return HalfForgetBiasInitNQS(lattice_size, units, seed)
