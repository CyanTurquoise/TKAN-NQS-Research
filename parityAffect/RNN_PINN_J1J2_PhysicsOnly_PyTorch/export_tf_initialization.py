"""Export the seed-991 TensorFlow PINN initialization and fixed reference rows."""

import argparse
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tf_initialization_seed991.npz",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    tf_model = load_module("tf_pinn_model", TF_ROOT / "model.py")
    tf_physics = load_module("tf_pinn_physics", TF_ROOT / "physics.py")
    model = tf_model.PeriodicRNN(
        2,
        arm="baseline",
        units=128,
        coupling_context=16,
        residual_init=1e-3,
        seed=991,
    )
    hamiltonian = tf_physics.J1J2Hamiltonian(2, bond_chunk=4)

    states = np.asarray(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 1],
            [0, 1, 0, 1],
            [0, 1, 1, 0],
            [1, 0, 0, 1],
            [1, 0, 1, 0],
            [1, 1, 0, 0],
            [1, 1, 1, 1],
        ],
        np.float32,
    )
    couplings = np.asarray([[0.0], [0.5], [0.2], [0.4]] * 2, np.float32)
    log_probabilities, log_amplitudes = model.log_probsamps(states, couplings)
    local_energies = hamiltonian(model, states, couplings, log_amplitudes)
    derivative_local_energies = hamiltonian.derivative(
        model, states, couplings, log_amplitudes
    )

    adapter = model.coupling_adapter
    np.savez(
        args.output,
        rnn_W=model.rnn.W.numpy(),
        rnn_b=model.rnn.b.numpy(),
        rnn_Wg=model.rnn.Wg.numpy(),
        rnn_bg=model.rnn.bg.numpy(),
        rnn_Wmerge=model.rnn.Wmerge.numpy(),
        readout_kernel=model.readout.kernel.numpy(),
        readout_bias=model.readout.bias.numpy(),
        phase_readout_kernel=model.phase_readout.kernel.numpy(),
        phase_readout_bias=model.phase_readout.bias.numpy(),
        coupling_residual_scale=adapter.residual_scale.numpy(),
        coupling_encoder_1_kernel=adapter.encoder.layers[0].kernel.numpy(),
        coupling_encoder_1_bias=adapter.encoder.layers[0].bias.numpy(),
        coupling_encoder_2_kernel=adapter.encoder.layers[1].kernel.numpy(),
        coupling_encoder_2_bias=adapter.encoder.layers[1].bias.numpy(),
        coupling_residual_1_kernel=adapter.net.layers[0].kernel.numpy(),
        coupling_residual_1_bias=adapter.net.layers[0].bias.numpy(),
        coupling_residual_2_kernel=adapter.net.layers[1].kernel.numpy(),
        coupling_residual_2_bias=adapter.net.layers[1].bias.numpy(),
        reference_samples=states,
        reference_couplings=couplings,
        reference_log_probabilities=log_probabilities.numpy(),
        reference_log_amplitudes=log_amplitudes.numpy(),
        reference_local_energies=local_energies.numpy(),
        reference_derivative_local_energies=derivative_local_energies.numpy(),
    )
    print(
        f"TF_INITIALIZATION_EXPORTED path={args.output} "
        f"parameters={model.parameter_count}",
        flush=True,
    )


if __name__ == "__main__":
    main()
