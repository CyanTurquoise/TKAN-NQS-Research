"""Read-only progress summary for the multi-seed run."""

import json
from pathlib import Path

import numpy as np

from protocol import ARMS, SEEDS, steps_for_arm


PROJECT = Path(__file__).resolve().parent
RUN_ROOT = PROJECT / "results/moss_shared_wavkan_j1j2_multiseed_20260904"


def raw_path_from_protocol(run_dir):
    protocol_path = run_dir / "protocol.json"
    if not protocol_path.is_file():
        return None
    return Path(json.loads(protocol_path.read_text())["raw_result_path"])


def main():
    complete = 0
    for seed in SEEDS:
        for arm in ARMS:
            run_dir = RUN_ROOT / f"seed_{seed}" / arm
            expected = steps_for_arm(arm)
            if (run_dir / "result.json").is_file():
                result = json.loads((run_dir / "result.json").read_text())
                rows = result["training_rows"]
                state = (
                    f"complete final={result['final_energy_per_site']:.8f} "
                    f"last10={result['last_10_mean_energy_per_site']:.8f}"
                )
                complete += 1
            else:
                raw_path = raw_path_from_protocol(run_dir)
                energy_path = raw_path / "meanEnergy.npy" if raw_path else None
                rows = len(np.load(energy_path)) if energy_path and energy_path.is_file() else 0
                state = "running_or_pending" if run_dir.exists() else "pending"
            print(
                f"seed={seed} arm={arm} rows={rows}/{expected} state={state}"
            )
    print(f"complete={complete}/{len(SEEDS) * len(ARMS)}")


if __name__ == "__main__":
    main()
