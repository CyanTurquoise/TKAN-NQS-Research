"""Reinitialize only the two packed main-gate kernels of the live winner."""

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


MAIN_GATE_GAUSSIAN_STD = 0.08
INPUT_KERNEL_SEED_OFFSET = 5201
RECURRENT_KERNEL_SEED_OFFSET = 5202


class MainGateGaussianInitNQS(ScaledProbabilityHeadInitNQS):
    """The 0.12x winner with iid Gaussian packed main-gate kernels."""

    def __init__(self, lattice_size, units=128, seed=101):
        super().__init__(
            lattice_size=lattice_size,
            units=units,
            seed=seed,
            kernel_scale=0.12,
        )
        self.cell.kernel.assign(
            tf.random.stateless_normal(
                self.cell.kernel.shape,
                seed=(seed, INPUT_KERNEL_SEED_OFFSET),
                stddev=MAIN_GATE_GAUSSIAN_STD,
                dtype=tf.float32,
            )
        )
        self.cell.recurrent_kernel.assign(
            tf.random.stateless_normal(
                self.cell.recurrent_kernel.shape,
                seed=(seed, RECURRENT_KERNEL_SEED_OFFSET),
                stddev=MAIN_GATE_GAUSSIAN_STD,
                dtype=tf.float32,
            )
        )


def build_model(lattice_size=10, units=128, seed=101):
    return MainGateGaussianInitNQS(
        lattice_size=lattice_size,
        units=units,
        seed=seed,
    )
