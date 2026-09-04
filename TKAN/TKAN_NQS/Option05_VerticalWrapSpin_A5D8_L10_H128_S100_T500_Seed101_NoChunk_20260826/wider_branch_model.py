"""Vertical-wrap-spin winner with KAN branch input width A increased 4 -> 5."""

import random
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
PARENT_SOURCE = (
    PROJECT.parent
    / "Option05_CausalPeriodicSpinPaths_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
sys.path.insert(0, str(PARENT_SOURCE))
from periodic_spin_models import (  # noqa: E402
    OPTION_CONFIGS,
    PeriodicBoundarySpinBranchCell,
    VerticalWrapSpinNQS,
)
sys.path.pop(0)


class WiderBranchVerticalWrapSpinNQS(VerticalWrapSpinNQS):
    """Keep the winning topology and change only sub_kan_input_dim to five."""

    def __init__(self, lattice_size, units=128, seed=101):
        tf.Module.__init__(self, name="option05_vertical_wrap_spin_a5_d8")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)
        self.option_id = 5
        self.option_config = OPTION_CONFIGS[5]
        self.units = units
        self.sub_kan_input_dim = 5
        self.sub_kan_output_dim = 8
        self.branch_specs = self.option_config["branch_specs"]
        self.cell = PeriodicBoundarySpinBranchCell(
            units=units,
            branch_specs=self.branch_specs,
            sub_kan_input_dim=self.sub_kan_input_dim,
            sub_kan_output_dim=self.sub_kan_output_dim,
            independent_projection_initializers=self.option_config[
                "independent_projection_initializers"
            ],
            seed=seed,
            name="vertical_wrap_spin_a5_d8_cell",
        )
        self.probability_head = keras.layers.Dense(2, name="probability_head")
        self.phase_head = keras.layers.Dense(2, name="phase_head")
        zero_spin = tf.zeros((1, 2), tf.float32)
        self.cell(
            zero_spin,
            self._zero_states(1),
            zero_spin,
            zero_spin,
            training=False,
        )
        zero_hidden = tf.zeros((1, units), tf.float32)
        self.probability_head(zero_hidden)
        self.phase_head(zero_hidden)
        self.set_lattice(lattice_size)


def build_model(lattice_size=10, units=128, seed=101):
    return WiderBranchVerticalWrapSpinNQS(lattice_size, units, seed)
