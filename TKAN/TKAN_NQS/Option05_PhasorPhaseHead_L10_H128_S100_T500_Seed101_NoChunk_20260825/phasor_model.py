"""Fixed-vertical Option 5 with one local conditional phasor phase head."""

import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
VERTICAL_SOURCE = (
    PROJECT.parent
    / "Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825"
)
sys.path.insert(0, str(VERTICAL_SOURCE))
from vertical_hidden_model import VerticalHiddenSnakeTKANNQS  # noqa: E402
sys.path.pop(0)


_PAIR_ANGLES = np.arange(1, 6, dtype=np.float32) * np.float32(np.pi / 12.0)
_ONE_SPIN_OFFSET_BIASES = np.stack(
    (_PAIR_ANGLES, -_PAIR_ANGLES), axis=1
).reshape(10)
PHASOR_OFFSET_BIASES = np.tile(_ONE_SPIN_OFFSET_BIASES, 2)


class PhasorPhaseVerticalHiddenNQS(VerticalHiddenSnakeTKANNQS):
    """Best spatial arm plus ten learned phasor offsets around its phase."""

    def __init__(
        self,
        lattice_size,
        units=128,
        num_phasors=11,
        seed=101,
    ):
        super().__init__(
            lattice_size=lattice_size,
            units=units,
            seed=seed,
        )
        self.num_phasors = int(num_phasors)
        self.phase_offset_head = keras.layers.Dense(
            2 * (self.num_phasors - 1),
            kernel_initializer="zeros",
            bias_initializer=keras.initializers.Constant(
                PHASOR_OFFSET_BIASES
            ),
            name="phase_offset_head",
        )
        self.phase_offset_head(tf.zeros((1, self.units), tf.float32))

    @property
    def trainable_variables(self):
        return list(super().trainable_variables) + list(
            self.phase_offset_head.trainable_variables
        )

    def _site_phases(self, hidden):
        base_phase = tf.constant(np.pi, tf.float32) * tf.nn.softsign(
            self.phase_head(hidden)
        )
        learned_offsets = tf.reshape(
            self.phase_offset_head(hidden),
            (tf.shape(hidden)[0], 2, self.num_phasors - 1),
        )
        anchor_offset = tf.zeros_like(learned_offsets[:, :, :1])
        offsets = tf.concat((anchor_offset, learned_offsets), axis=2)
        angles = base_phase[:, :, tf.newaxis] + offsets
        real_sum = tf.reduce_sum(tf.cos(angles), axis=2)
        imaginary_sum = tf.reduce_sum(tf.sin(angles), axis=2)
        return tf.math.atan2(imaginary_sum, real_sum)


def build_model(
    lattice_size=10,
    units=128,
    num_phasors=11,
    seed=101,
):
    return PhasorPhaseVerticalHiddenNQS(
        lattice_size=lattice_size,
        units=units,
        num_phasors=num_phasors,
        seed=seed,
    )
