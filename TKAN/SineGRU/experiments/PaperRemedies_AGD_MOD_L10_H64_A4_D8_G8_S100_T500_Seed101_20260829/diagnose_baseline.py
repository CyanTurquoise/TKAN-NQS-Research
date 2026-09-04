"""Create the matched checkpoint diagnostic for the existing untouched baseline."""

import argparse
import json
import os
import sys
from pathlib import Path

import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
SINEGRU = PROJECT.parents[1]
sys.path.insert(0, str(SINEGRU.parent))

from SineGRU import PeriodicSineGRUNQS  # noqa: E402
from diagnostics import checkpoint_diagnostics  # noqa: E402
from physics import BarePeriodicHeisenbergHamiltonian  # noqa: E402
from protocol import DIAGNOSTIC_SAMPLES, DIAGNOSTIC_SEED  # noqa: E402


BASELINE_RUN = (
    SINEGRU
    / "experiments/L10_H64_A4_D8_G8_S100_T500_LR5e4_Seed101_GPU_20260829"
    / "results/l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260829"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    gpu = tf.config.list_physical_devices("GPU")[0]
    tf.config.experimental.set_memory_growth(gpu, True)
    model = PeriodicSineGRUNQS(
        10,
        use_complex=True,
        h_symmetries=False,
        seed=101,
    )
    status = tf.train.Checkpoint(model=model).restore(
        str(BASELINE_RUN / "checkpoint/model")
    )
    status.expect_partial()
    status.assert_nontrivial_match()
    hamiltonian = BarePeriodicHeisenbergHamiltonian(10)
    diagnostics = checkpoint_diagnostics(
        model,
        hamiltonian,
        DIAGNOSTIC_SAMPLES,
        DIAGNOSTIC_SEED,
    )
    payload = {
        "variant": "baseline_softmax_adam",
        "source_checkpoint": str(BASELINE_RUN / "checkpoint/model"),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "parameter_count": model.parameter_count,
        "diagnostics": diagnostics,
    }
    with args.output.open("x") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
