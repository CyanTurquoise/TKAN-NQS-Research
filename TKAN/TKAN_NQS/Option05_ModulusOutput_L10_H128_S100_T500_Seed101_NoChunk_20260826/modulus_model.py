"""Best periodic TKAN with square-modulus conditional normalization."""

import sys
from pathlib import Path

import tensorflow as tf

PROJECT=Path(__file__).resolve().parent
PARENT_SOURCE=PROJECT.parent/"Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826"
sys.path.insert(0,str(PARENT_SOURCE))
from vertical_wrap_hidden_model import VerticalWrapSpinHiddenNQS  # noqa: E402
sys.path.pop(0)


class ModulusOutputNQS(VerticalWrapSpinHiddenNQS):
    """Interpret Dense(2) outputs through r^2/sum(r^2), returned as log logits."""

    def _site_logits(self,hidden):
        raw=self.probability_head(hidden)
        squared=tf.square(raw)
        return tf.math.log(squared)-tf.math.log(
            tf.reduce_sum(squared,axis=1,keepdims=True)
        )


def build_model(lattice_size=10,units=128,seed=101):
    return ModulusOutputNQS(lattice_size,units,seed)
