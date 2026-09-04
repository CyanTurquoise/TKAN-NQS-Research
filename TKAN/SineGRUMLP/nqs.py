"""Unchanged Moss-style NQS workflow applied to the MLP branch backbone."""

import numpy as np
import keras
import tensorflow as tf

from SineGRU.nqs import PeriodicSineGRUNQS

from .model import LOCAL_SPIN_DIM, PeriodicMLPGRU


@keras.utils.register_keras_serializable(package="sine_gru_mlp")
class PeriodicMLPGRUNQS(PeriodicSineGRUNQS, PeriodicMLPGRU):
    """Periodic MLP-GRU with the exact SineGRU sampling/scoring methods."""

    def __init__(
        self,
        lattice_size,
        use_complex=False,
        h_symmetries=True,
        seed=111,
        kernel_initializer="glorot_uniform",
        tf_dtype=tf.float32,
        **kwargs,
    ):
        PeriodicMLPGRU.__init__(
            self,
            lattice_size=lattice_size,
            seed=seed,
            **kwargs,
        )
        self.Nx = lattice_size
        self.Ny = lattice_size
        self.N_spins = self.num_spins
        self.local_hilbert_space = LOCAL_SPIN_DIM
        self.use_complex = use_complex
        self.h_symmetries = h_symmetries
        self.tf_dtype = tf_dtype
        if self.use_complex:
            self.dense_phase = keras.layers.Dense(
                self.local_hilbert_space,
                name="RNNWF_dense_phase",
                dtype=self.tf_dtype,
                kernel_initializer=kernel_initializer,
            )
            self.dense_phase(tf.zeros((1, self.cell.units), self.tf_dtype))
