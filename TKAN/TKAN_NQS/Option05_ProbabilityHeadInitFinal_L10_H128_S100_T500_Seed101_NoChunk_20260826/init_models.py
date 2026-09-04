"""Probability-head initialization scales on the best periodic TKAN."""

import sys
from pathlib import Path

PROJECT=Path(__file__).resolve().parent
PARENT_SOURCE=PROJECT.parent/"Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826"
sys.path.insert(0,str(PARENT_SOURCE))
from vertical_wrap_hidden_model import VerticalWrapSpinHiddenNQS  # noqa: E402
sys.path.pop(0)

ARM_SCALES={"fourteen_hundredths_probability_head":0.14,"sixteen_hundredths_probability_head":0.16}

class ScaledProbabilityHeadInitNQS(VerticalWrapSpinHiddenNQS):
    """Multiply only the initialized Dense probability kernel by a fixed scale."""

    def __init__(self,lattice_size,units=128,seed=101,kernel_scale=0.0):
        super().__init__(lattice_size=lattice_size,units=units,seed=seed)
        self.probability_head.kernel.assign(
            kernel_scale*self.probability_head.kernel
        )

def build_model(arm_id,lattice_size=10,units=128,seed=101):
    return ScaledProbabilityHeadInitNQS(
        lattice_size,units,seed,kernel_scale=ARM_SCALES[arm_id]
    )
