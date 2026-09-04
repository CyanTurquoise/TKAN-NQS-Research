"""Exact-MOD output variants of Option 5 and the best bare TKAN."""

import sys
from pathlib import Path

import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
NQS_ROOT = PROJECT.parent

OPTION5_SOURCE = (
    NQS_ROOT / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
)
sys.path.insert(0, str(OPTION5_SOURCE))
from model import SnakeTKANOptionNQS  # noqa: E402
sys.path.pop(0)

BEST_BARE_SOURCE = (
    NQS_ROOT
    / "Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
sys.path.insert(0, str(BEST_BARE_SOURCE))
from forget_bias_model import HalfForgetBiasInitNQS  # noqa: E402
sys.path.pop(0)


class ExactModulusOutputMixin:
    """Interpret the unchanged Dense(2) outputs with the paper's Eq. (10)."""

    @staticmethod
    def modulus_probabilities(raw_outputs):
        squared = tf.square(raw_outputs)
        return squared / tf.reduce_sum(squared, axis=-1, keepdims=True)

    def _site_logits(self, hidden):
        probabilities = self.modulus_probabilities(self.probability_head(hidden))
        return tf.math.log(probabilities)


class Option5ExactModulusNQS(ExactModulusOutputMixin, SnakeTKANOptionNQS):
    """Unmodified five-branch Option 5 with exact MOD conditionals."""

    def __init__(self, lattice_size, units=128, seed=101):
        super().__init__(
            lattice_size=lattice_size,
            option_id="option_05_wide_sine",
            units=units,
            seed=seed,
        )


class BestBareExactModulusNQS(ExactModulusOutputMixin, HalfForgetBiasInitNQS):
    """The frozen best bare TKAN with only softmax replaced by exact MOD."""


def build_model(arm_id, lattice_size=10, units=128, seed=101):
    if arm_id == "option5_mod":
        return Option5ExactModulusNQS(lattice_size, units, seed)
    if arm_id == "best_bare_mod":
        return BestBareExactModulusNQS(lattice_size, units, seed)
    raise ValueError(f"unsupported TKAN MOD arm: {arm_id}")
