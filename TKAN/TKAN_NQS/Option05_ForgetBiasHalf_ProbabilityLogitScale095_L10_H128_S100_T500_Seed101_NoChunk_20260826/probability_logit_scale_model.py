"""Temper only the probability logits of the half-forget-bias winner."""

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


PROBABILITY_LOGIT_SCALE = 0.95
SOFTMAX_TEMPERATURE = 1.0 / PROBABILITY_LOGIT_SCALE


class ProbabilityLogitScale095NQS(HalfForgetBiasInitNQS):
    """Apply one fixed multiplier to every conditional probability logit."""

    def _site_logits(self, hidden):
        return PROBABILITY_LOGIT_SCALE * self.probability_head(hidden)


def build_model(lattice_size=10, units=128, seed=101):
    return ProbabilityLogitScale095NQS(lattice_size, units, seed)
