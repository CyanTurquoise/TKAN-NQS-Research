"""Add one learned mean-centering scalar to the amplitude readout only."""

import importlib.util
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
PARENT_SOURCE = (
    PROJECT.parent
    / "Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
PARENT_SPEC = importlib.util.spec_from_file_location(
    "probability_hidden_centering_half_forget_parent",
    PARENT_SOURCE / "forget_bias_model.py",
)
PARENT_MODELS = importlib.util.module_from_spec(PARENT_SPEC)
PARENT_SPEC.loader.exec_module(PARENT_MODELS)
HalfForgetBiasInitNQS = PARENT_MODELS.HalfForgetBiasInitNQS


class ProbabilityHiddenCenteringNQS(HalfForgetBiasInitNQS):
    """Center only the probability-head input by a learned scalar amount."""

    def __init__(self, lattice_size, units=128, seed=101):
        super().__init__(lattice_size=lattice_size, units=units, seed=seed)
        self.probability_hidden_centering_scale = keras.Variable(
            np.float32(0.0),
            trainable=True,
            name="probability_hidden_centering_scale",
        )

    @property
    def trainable_variables(self):
        return list(super().trainable_variables) + [
            self.probability_hidden_centering_scale
        ]

    def _probability_hidden(self, hidden):
        hidden_mean = tf.reduce_mean(hidden, axis=1, keepdims=True)
        return hidden - self.probability_hidden_centering_scale * hidden_mean

    def _site_logits(self, hidden):
        return self.probability_head(self._probability_hidden(hidden))


def build_model(lattice_size=10, units=128, seed=101):
    return ProbabilityHiddenCenteringNQS(lattice_size, units, seed)
