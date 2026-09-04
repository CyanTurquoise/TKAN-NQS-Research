"""Per-channel zero-delta KAN-to-candidate coupling."""

import random
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
SCALAR_SOURCE = (
    PROJECT.parent
    / "Option05_KANCandidateCoupling_L10_H128_S100_T500_Seed101_NoChunk_20260825"
)
sys.path.insert(0, str(SCALAR_SOURCE))
from kan_candidate_model import (  # noqa: E402
    ContextAwareBranchTKANCell,
    KANCandidateCoupledCell,
    KANCandidateCoupledNQS,
    OPTION_CONFIGS,
)
sys.path.pop(0)


class VectorKANCandidateCoupledCell(ContextAwareBranchTKANCell):
    """The scalar candidate coupling generalized to one strength per H channel."""

    call = KANCandidateCoupledCell.call

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.candidate_kan_scale = self.add_weight(
            name="candidate_kan_scale",
            shape=(self.units,),
            initializer="zeros",
        )


class VectorKANCandidateCoupledNQS(KANCandidateCoupledNQS):
    """Context-aware winner with an H-vector KAN candidate strength."""

    def __init__(self, lattice_size, units=128, seed=101):
        tf.Module.__init__(self, name="option05_vector_kan_candidate_coupling")
        random.seed(seed)
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)
        self.option_id = 5
        self.option_config = OPTION_CONFIGS[5]
        self.units = units
        self.sub_kan_input_dim = self.option_config["sub_kan_input_dim"]
        self.sub_kan_output_dim = self.option_config["sub_kan_output_dim"]
        self.branch_specs = self.option_config["branch_specs"]
        self.cell = VectorKANCandidateCoupledCell(
            units=units,
            branch_specs=self.branch_specs,
            sub_kan_input_dim=self.sub_kan_input_dim,
            sub_kan_output_dim=self.sub_kan_output_dim,
            independent_projection_initializers=self.option_config[
                "independent_projection_initializers"
            ],
            seed=seed,
            name="vector_kan_candidate_coupled_cell",
        )
        self.probability_head = keras.layers.Dense(2, name="probability_head")
        self.phase_head = keras.layers.Dense(2, name="phase_head")
        zero_input = tf.zeros((1, 2), tf.float32)
        self.cell(zero_input, self._zero_states(1), training=False)
        zero_hidden = tf.zeros((1, units), tf.float32)
        self.probability_head(zero_hidden)
        self.phase_head(zero_hidden)
        self.set_lattice(lattice_size)


def build_model(lattice_size=10, units=128, seed=101):
    return VectorKANCandidateCoupledNQS(lattice_size, units, seed)
