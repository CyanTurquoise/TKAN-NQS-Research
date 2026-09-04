"""Check that shared seed-991 RNN/readout weights equal parityAffect."""

import importlib.util
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
BASELINE_ROOT = ROOT.parent


def main():
    spec = importlib.util.spec_from_file_location(
        "parityaffect_baseline_model", BASELINE_ROOT / "model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.PeriodicRNN(2, arm="baseline", units=128, seed=991)
    initialization = np.load(ROOT / "tf_initialization_seed991.npz")
    pairs = (
        (model.rnn.W.numpy(), initialization["rnn_W"]),
        (model.rnn.b.numpy(), initialization["rnn_b"]),
        (model.rnn.Wg.numpy(), initialization["rnn_Wg"]),
        (model.rnn.bg.numpy(), initialization["rnn_bg"]),
        (model.rnn.Wmerge.numpy(), initialization["rnn_Wmerge"]),
        (model.readout.kernel.numpy(), initialization["readout_kernel"]),
        (model.readout.bias.numpy(), initialization["readout_bias"]),
        (
            model.phase_readout.kernel.numpy(),
            initialization["phase_readout_kernel"],
        ),
        (model.phase_readout.bias.numpy(), initialization["phase_readout_bias"]),
    )
    for baseline, exported in pairs:
        np.testing.assert_array_equal(baseline, exported)
    print("BASELINE_INITIALIZATION_PASS shared_tensors=9", flush=True)


if __name__ == "__main__":
    main()
