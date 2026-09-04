"""Combine the successful +0.5 forget bias with prior 0.10 output scaling."""

import importlib.util
from pathlib import Path

import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
PARENT_SOURCE = (
    PROJECT.parent
    / "Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
PARENT_SPEC = importlib.util.spec_from_file_location(
    "forget_bias_half_probability_init_010_parent",
    PARENT_SOURCE / "forget_bias_model.py",
)
PARENT_MODELS = importlib.util.module_from_spec(PARENT_SPEC)
PARENT_SPEC.loader.exec_module(PARENT_MODELS)
ScaledProbabilityHeadInitNQS = PARENT_MODELS.ScaledProbabilityHeadInitNQS
HalfForgetBiasInitNQS = PARENT_MODELS.HalfForgetBiasInitNQS


PROBABILITY_KERNEL_SCALE = 0.10
FORGET_BIAS_INITIAL_VALUE = 0.5


class ForgetBiasHalfProbabilityInit010NQS(ScaledProbabilityHeadInitNQS):
    """Change only the probability scale relative to the +0.5 winner."""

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
    return ForgetBiasHalfProbabilityInit010NQS(lattice_size, units, seed)
