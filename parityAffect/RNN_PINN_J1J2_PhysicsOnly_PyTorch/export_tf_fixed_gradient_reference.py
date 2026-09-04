"""Export a deterministic TensorFlow PINN loss and full parameter gradient."""

import importlib.util
from pathlib import Path

import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parent
TF_ROOT = ROOT.parent / "RNN_PINN_J1J2_PhysicsOnly"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def segment_mean(values, ids, groups):
    sums = tf.math.unsorted_segment_sum(values, ids, groups)
    counts = tf.math.unsorted_segment_sum(tf.ones_like(ids, tf.float32), ids, groups)
    return sums / tf.cast(counts, values.dtype)


def abs_square(values):
    return tf.math.real(tf.math.conj(values) * values)


def residual_surrogate(elements, logp, ids, groups):
    group_loss = segment_mean(elements, ids, groups)
    group_logp = tf.math.unsorted_segment_sum(logp, ids, groups)
    return tf.reduce_mean(group_loss) + tf.reduce_mean(
        tf.stop_gradient(group_loss) * group_logp
    ), group_loss


def main():
    tf_model = load_module("tf_gradient_model", TF_ROOT / "model.py")
    tf_physics = load_module("tf_gradient_physics", TF_ROOT / "physics.py")
    model = tf_model.PeriodicRNN(
        2,
        arm="baseline",
        units=128,
        coupling_context=16,
        residual_init=1e-3,
        seed=991,
    )
    hamiltonian = tf_physics.J1J2Hamiltonian(2, bond_chunk=4)
    samples = tf.constant(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ],
        tf.float32,
    )
    couplings = tf.Variable([[0.0], [0.0], [0.5], [0.5]], tf.float32)
    condition_id = tf.constant([0, 0, 1, 1], tf.int32)

    with tf.GradientTape() as parameter_tape:
        with tf.GradientTape(
            persistent=True, watch_accessed_variables=False
        ) as coupling_tape:
            coupling_tape.watch(couplings)
            logp, logpsi = model.log_probsamps(samples, couplings)
            local_energy = hamiltonian(model, samples, couplings, logpsi)
            log_real_sum = tf.reduce_sum(tf.math.real(logpsi))
            log_imag_sum = tf.reduce_sum(tf.math.imag(logpsi))
            energy_real_sum = tf.reduce_sum(tf.math.real(local_energy))
            energy_imag_sum = tf.reduce_sum(tf.math.imag(local_energy))
        dlog = tf.complex(
            coupling_tape.gradient(log_real_sum, couplings)[:, 0],
            coupling_tape.gradient(log_imag_sum, couplings)[:, 0],
        )
        dlocal = tf.complex(
            coupling_tape.gradient(energy_real_sum, couplings)[:, 0],
            coupling_tape.gradient(energy_imag_sum, couplings)[:, 0],
        )
        mean_energy = segment_mean(local_energy, condition_id, 2)
        centered = local_energy - tf.gather(mean_energy, condition_id)
        energy_surrogate = 2.0 * tf.math.real(
            tf.reduce_mean(
                segment_mean(
                    tf.math.conj(logpsi) * tf.stop_gradient(centered),
                    condition_id,
                    2,
                )
            )
        )
        derivative_operator = hamiltonian.derivative(
            model, samples, couplings, logpsi
        )
        mean_operator = segment_mean(derivative_operator, condition_id, 2)
        covariance = segment_mean(
            tf.math.conj(dlog) * centered, condition_id, 2
        )
        total_derivative = tf.math.real(mean_operator) + 2.0 * tf.math.real(
            covariance
        )
        gradient_residual = dlocal - tf.complex(
            tf.gather(total_derivative, condition_id),
            tf.zeros(4, tf.float32),
        )
        variance_surrogate, variance = residual_surrogate(
            abs_square(centered), logp, condition_id, 2
        )
        gradient_surrogate, gradient_loss = residual_surrogate(
            abs_square(gradient_residual), logp, condition_id, 2
        )
        loss = energy_surrogate + 0.01 * variance_surrogate + 0.001 * gradient_surrogate
    gradients = parameter_tape.gradient(loss, model.trainable_variables)

    names = (
        "rnn_W",
        "rnn_b",
        "rnn_Wg",
        "rnn_bg",
        "rnn_Wmerge",
        "readout_kernel",
        "readout_bias",
        "phase_readout_kernel",
        "phase_readout_bias",
        "coupling_residual_scale",
        "coupling_encoder_1_kernel",
        "coupling_encoder_1_bias",
        "coupling_encoder_2_kernel",
        "coupling_encoder_2_bias",
        "coupling_residual_1_kernel",
        "coupling_residual_1_bias",
        "coupling_residual_2_kernel",
        "coupling_residual_2_bias",
    )
    payload = {f"gradient_{name}": gradient.numpy() for name, gradient in zip(names, gradients)}
    payload.update(
        {
            "samples": samples.numpy(),
            "couplings": couplings.numpy(),
            "loss": loss.numpy(),
            "mean_energy": mean_energy.numpy(),
            "variance": variance.numpy(),
            "gradient_loss": gradient_loss.numpy(),
            "total_derivative": total_derivative.numpy(),
        }
    )
    output = ROOT / "tf_fixed_gradient_reference_seed991.npz"
    np.savez(output, **payload)
    print(f"TF_FIXED_GRADIENT_EXPORTED path={output}", flush=True)


if __name__ == "__main__":
    main()
