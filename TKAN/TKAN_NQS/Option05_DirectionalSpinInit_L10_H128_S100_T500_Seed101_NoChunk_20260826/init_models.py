"""Gaussian initialization scales for the two directional branch-spin kernels."""

import sys
from pathlib import Path

import tensorflow as tf

PROJECT=Path(__file__).resolve().parent
PARENT_SOURCE=PROJECT.parent/"Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826"
sys.path.insert(0,str(PARENT_SOURCE))
from vertical_wrap_hidden_model import VerticalWrapSpinHiddenNQS  # noqa: E402
sys.path.pop(0)

ARM_STDS={"spin_kernel_std_002":0.02,"spin_kernel_std_004":0.04}

class DirectionalSpinInitNQS(VerticalWrapSpinHiddenNQS):
    def __init__(self,lattice_size,units=128,seed=101,spin_std=0.02):
        super().__init__(lattice_size=lattice_size,units=units,seed=seed)
        self.probability_head.kernel.assign(0.12*self.probability_head.kernel)
        self.cell.branch_vertical_spin_kernel.assign(
            tf.random.stateless_normal(
                self.cell.branch_vertical_spin_kernel.shape,
                seed=(seed,4101),stddev=spin_std,dtype=tf.float32,
            )
        )
        self.cell.branch_boundary_spin_kernel.assign(
            tf.random.stateless_normal(
                self.cell.branch_boundary_spin_kernel.shape,
                seed=(seed,4102),stddev=spin_std,dtype=tf.float32,
            )
        )

def build_model(arm_id,lattice_size=10,units=128,seed=101):
    return DirectionalSpinInitNQS(lattice_size,units,seed,ARM_STDS[arm_id])
