"""Vertical-wrap-spin model without wrap-hidden scales and 0.1x probability init."""

import sys
from pathlib import Path

PROJECT=Path(__file__).resolve().parent
SOURCE=PROJECT.parent/"Option05_CausalPeriodicSpinPaths_L10_H128_S100_T500_Seed101_NoChunk_20260826"
sys.path.insert(0,str(SOURCE))
from periodic_spin_models import VerticalWrapSpinNQS  # noqa: E402
sys.path.pop(0)

class VerticalWrapSpinProbInit01NQS(VerticalWrapSpinNQS):
    def __init__(self,lattice_size,units=128,seed=101):
        super().__init__(lattice_size=lattice_size,units=units,seed=seed)
        self.probability_head.kernel.assign(0.1*self.probability_head.kernel)

def build_model(lattice_size=10,units=128,seed=101):
    return VerticalWrapSpinProbInit01NQS(lattice_size,units,seed)
