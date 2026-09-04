"""Real-GPU forward, backward, optimizer, and local-energy smoke test."""

import tensorflow as tf

from model import SnakeTKANNQS
from physics import HeisenbergHamiltonian
from train import make_train_step


def main():
    gpu = tf.config.list_physical_devices("GPU")[0]
    tf.config.experimental.set_memory_growth(gpu, True)
    with tf.device("/GPU:0"):
        model = SnakeTKANNQS(2, units=8, seed=17)
        hamiltonian = HeisenbergHamiltonian(2, bond_chunk=4)
        samples = model.sample(4)
        with tf.GradientTape() as tape:
            _, log_amplitudes = model.log_probsamps(samples)
            loss = tf.reduce_sum(tf.math.real(log_amplitudes)) + tf.reduce_sum(
                tf.math.imag(log_amplitudes)
            )
        gradients = tape.gradient(loss, model.trainable_variables)
        before = [variable.numpy().copy() for variable in model.trainable_variables]
        optimizer = tf.keras.optimizers.Adam(5e-5)
        values = make_train_step(
            model,
            hamiltonian,
            optimizer,
            samples_per_step=4,
            energy_sample_chunk=2,
        )()
        changed = [
            bool(tf.reduce_any(before_value != variable.numpy()))
            for before_value, variable in zip(before, model.trainable_variables)
        ]

    assert "GPU:0" in samples.device
    assert all(gradient is not None for gradient in gradients)
    assert all(bool(tf.reduce_all(tf.math.is_finite(gradient))) for gradient in gradients)
    assert all(bool(tf.reduce_all(tf.math.is_finite(value))) for value in values)
    assert all(bool(tf.reduce_all(tf.math.is_finite(variable.value))) for variable in model.trainable_variables)
    assert any(flag for flag, variable in zip(changed, model.trainable_variables) if variable.path.startswith("tkan_cell"))
    assert any(flag for flag, variable in zip(changed, model.trainable_variables) if variable.path.startswith("RNNWF_dense/"))
    assert any(flag for flag, variable in zip(changed, model.trainable_variables) if variable.path.startswith("RNNWF_dense_phase/"))
    print(
        f"GPU_SMOKE_PASS gpu={gpu.name} sample_device={samples.device} "
        f"variables={len(model.trainable_variables)} parameters={model.parameter_count}",
        flush=True,
    )


if __name__ == "__main__":
    main()
