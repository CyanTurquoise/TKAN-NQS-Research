"""Parameter-matched Morlet WavKAN with per-output shared scale/shift."""

import math

import tensorflow as tf


class MorletWavKAN(tf.keras.layers.Layer):
    """Bias-free Morlet map tying scale/translation across input edges."""

    def __init__(self, units, omega0=5.0, seed=3101, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.omega0 = omega0
        self.seed = seed

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        bound = 1.0 / math.sqrt(input_dim)
        shared_parameter_shape = (self.units, 1)
        amplitude_shape = (self.units, input_dim)
        self.scale = self.add_weight(
            name="scale",
            shape=shared_parameter_shape,
            initializer="ones",
            trainable=True,
        )
        self.translation = self.add_weight(
            name="translation",
            shape=shared_parameter_shape,
            initializer="zeros",
            trainable=True,
        )
        self.wavelet_weights = self.add_weight(
            name="wavelet_weights",
            shape=amplitude_shape,
            initializer=tf.keras.initializers.RandomUniform(
                minval=-bound,
                maxval=bound,
                seed=self.seed,
            ),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        standardized = (
            inputs[:, tf.newaxis, :] - self.translation[tf.newaxis, :, :]
        ) / self.scale[tf.newaxis, :, :]
        wavelet = tf.cos(self.omega0 * standardized) * tf.exp(
            -0.5 * tf.square(standardized)
        )
        return tf.reduce_sum(
            wavelet * self.wavelet_weights[tf.newaxis, :, :],
            axis=2,
        )
