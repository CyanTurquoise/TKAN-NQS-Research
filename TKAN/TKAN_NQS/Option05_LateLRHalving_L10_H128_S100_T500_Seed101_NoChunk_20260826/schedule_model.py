"""Best 0.12x-initialized periodic model shared by LR schedule arms."""

import sys
from pathlib import Path

PROJECT=Path(__file__).resolve().parent
SOURCE=PROJECT.parent/"Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826"
sys.path.insert(0,str(SOURCE))
from init_models import build_model as build_initialized_model  # noqa: E402
sys.path.pop(0)

ARM_HALVING_STEPS={"halve_after_350":350,"halve_after_400":400}

def build_model(arm_id,lattice_size=10,units=128,seed=101):
    return build_initialized_model("twelve_hundredths_probability_head",lattice_size,units,seed)
