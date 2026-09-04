"""Small, deterministic forward pass through the original TKAN layer."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ORIGINAL_MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ORIGINAL_MODEL))

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

from tkan import TKAN  # noqa: E402


def main() -> None:
    physical_gpus = tf.config.list_physical_devices("GPU")
    for gpu in physical_gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    keras.utils.set_random_seed(7)
    inputs = tf.random.normal((2, 10, 3))
    layer = TKAN(
        8,
        sub_kan_configs=[0, 1, 2, 3, 4],
        return_sequences=True,
        return_state=True,
        seed=7,
    )
    sequence, *states = layer(inputs, training=False)

    print(f"backend={keras.backend.backend()}")
    print(f"physical_gpus={[gpu.name for gpu in physical_gpus]}")
    print(f"sequence_shape={tuple(sequence.shape)}")
    print(f"sequence_device={sequence.device}")
    print(f"state_shapes={[tuple(state.shape) for state in states]}")
    print(f"trainable_parameters={layer.count_params()}")
    print(f"finite={bool(tf.reduce_all(tf.math.is_finite(sequence)))}")


if __name__ == "__main__":
    main()
