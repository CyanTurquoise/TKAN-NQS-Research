"""Train exactly one of the seven locked TKAN-NQS structural options."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
sys.path.insert(0, str(WORKSPACE))

from model import ExperimentalSnakeTKANNQS, option_config  # noqa: E402
from physics import HeisenbergHamiltonian  # noqa: E402
from protocol import (  # noqa: E402
    BOND_CHUNK,
    ENERGY_SAMPLE_CHUNK,
    LATTICE_SIZE,
    LEARNING_RATE,
    OPTION_IDS,
    PRINT_EVERY,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from train import best_energy, train_steps  # noqa: E402
from verify_sources import verified_source_manifest  # noqa: E402


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--option", choices=OPTION_IDS, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    output = args.output_root / args.option
    output.mkdir(parents=True, exist_ok=True)
    sources = verified_source_manifest()
    started = time.time()

    model = ExperimentalSnakeTKANNQS(
        option_id=args.option,
        lattice_size=LATTICE_SIZE,
        units=UNITS,
        seed=SEED,
    )
    hamiltonian = HeisenbergHamiltonian(LATTICE_SIZE, BOND_CHUNK)
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
    protocol = experiment_protocol(
        args.option,
        option_config(args.option),
        model.parameter_count,
        sources,
    )
    with (output / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)

    print(
        f"RUN_START option={args.option} L={LATTICE_SIZE} steps={STEPS} "
        f"samples={TRAIN_SAMPLES} lr={LEARNING_RATE} "
        f"parameters={model.parameter_count} "
        f"gpus={tf.config.list_physical_devices('GPU')}",
        flush=True,
    )
    rows = train_steps(
        model,
        hamiltonian,
        optimizer,
        STEPS,
        samples_per_step=TRAIN_SAMPLES,
        energy_sample_chunk=ENERGY_SAMPLE_CHUNK,
        learning_rate=lambda step: LEARNING_RATE,
        print_every=PRINT_EVERY,
    )
    write_csv(output / "training.csv", rows)

    checkpoint_dir = output / "checkpoint"
    checkpoint_dir.mkdir()
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer).write(
        str(checkpoint_dir / "model")
    )
    result = {
        **protocol,
        "training_rows": len(rows),
        "first_energy_per_site": rows[0]["energy_per_site"],
        "final_energy_per_site": rows[-1]["energy_per_site"],
        "best_energy_per_site": best_energy(rows),
        "final_minus_first_energy_per_site": (
            rows[-1]["energy_per_site"] - rows[0]["energy_per_site"]
        ),
        "training_seconds": sum(row["step_seconds"] for row in rows),
        "wall_seconds": time.time() - started,
        "checkpoint": checkpoint,
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
    }
    with (output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"RUN_DONE option={args.option} "
        f"first={result['first_energy_per_site']:.8f} "
        f"final={result['final_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} "
        f"result={output / 'result.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
