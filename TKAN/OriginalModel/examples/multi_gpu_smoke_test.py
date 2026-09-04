"""Verify one TKAN training step replicated across two TensorFlow GPUs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ORIGINAL_MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ORIGINAL_MODEL))

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from tkan import TKAN  # noqa: E402


def main() -> None:
    physical_gpus = tf.config.list_physical_devices("GPU")
    if len(physical_gpus) < 2:
        raise RuntimeError(
            f"Two visible GPUs are required; TensorFlow found {physical_gpus}."
        )
    for gpu in physical_gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    strategy = tf.distribute.MirroredStrategy(devices=["/GPU:0", "/GPU:1"])
    keras.utils.set_random_seed(13)
    with strategy.scope():
        model = keras.Sequential(
            [
                keras.layers.Input(shape=(10, 3)),
                TKAN(8, sub_kan_configs=[1, 2, 3], seed=13),
                keras.layers.Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")

    rng = np.random.default_rng(13)
    inputs = rng.normal(size=(32, 10, 3)).astype("float32")
    targets = rng.normal(size=(32, 1)).astype("float32")
    loss = float(model.train_on_batch(inputs, targets))

    print(f"physical_gpus={[gpu.name for gpu in physical_gpus]}")
    print(f"replicas_in_sync={strategy.num_replicas_in_sync}")
    print(f"train_loss={loss}")
    print(f"finite={bool(np.isfinite(loss))}")


if __name__ == "__main__":
    main()
