"""Run one arm of the matched fresh-start RNN-versus-TKAN comparison."""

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

from parityAffect.model import PeriodicRNN  # noqa: E402

from model import CorrectedMultiBranchSnakeTKANNQS  # noqa: E402
from physics import HeisenbergHamiltonian  # noqa: E402
from protocol import (  # noqa: E402
    BOND_CHUNK,
    ENERGY_SAMPLE_CHUNK,
    LATTICE_SIZE,
    LEARNING_RATE,
    PRINT_EVERY,
    RNN_UNITS,
    SEED,
    STEPS,
    TKAN_BRANCH_CONFIGS,
    TKAN_SUB_INPUT_DIM,
    TKAN_SUB_OUTPUT_DIM,
    TKAN_UNITS,
    TRAIN_SAMPLES,
    comparison_protocol,
)
from train import best_energy, train_steps  # noqa: E402


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("rnn", "tkan"), required=True)
    parser.add_argument("--lattice-size", type=int, default=LATTICE_SIZE)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--samples", type=int, default=TRAIN_SAMPLES)
    parser.add_argument("--energy-sample-chunk", type=int, default=ENERGY_SAMPLE_CHUNK)
    parser.add_argument("--bond-chunk", type=int, default=BOND_CHUNK)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--print-every", type=int, default=PRINT_EVERY)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    if args.model == "rnn":
        model = PeriodicRNN(
            args.lattice_size,
            arm="baseline",
            units=RNN_UNITS,
            seed=args.seed,
        )
    else:
        model = CorrectedMultiBranchSnakeTKANNQS(
            args.lattice_size,
            units=TKAN_UNITS,
            sub_kan_configs=TKAN_BRANCH_CONFIGS,
            sub_kan_input_dim=TKAN_SUB_INPUT_DIM,
            sub_kan_output_dim=TKAN_SUB_OUTPUT_DIM,
            seed=args.seed,
        )

    hamiltonian = HeisenbergHamiltonian(args.lattice_size, args.bond_chunk)
    optimizer = tf.keras.optimizers.Adam(args.learning_rate)
    protocol = comparison_protocol(args.model)
    protocol.update(
        {
            "lattice_size": args.lattice_size,
            "steps": args.steps,
            "samples_per_step": args.samples,
            "energy_sample_chunk": args.energy_sample_chunk,
            "bond_chunk": args.bond_chunk,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
        }
    )
    with (args.output / "protocol.json").open("w") as handle:
        json.dump(protocol, handle, indent=2)

    print(
        f"RUN_START model={args.model} L={args.lattice_size} steps={args.steps} "
        f"samples={args.samples} lr={args.learning_rate} "
        f"parameters={model.parameter_count} "
        f"gpus={tf.config.list_physical_devices('GPU')}",
        flush=True,
    )
    rows = train_steps(
        model,
        hamiltonian,
        optimizer,
        args.steps,
        samples_per_step=args.samples,
        energy_sample_chunk=args.energy_sample_chunk,
        learning_rate=lambda step: args.learning_rate,
        print_every=args.print_every,
    )
    write_csv(args.output / "training.csv", rows)

    checkpoint_dir = args.output / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer).write(
        str(checkpoint_dir / "model")
    )
    result = {
        **protocol,
        "parameter_count": model.parameter_count,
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
    with (args.output / "result.json").open("w") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"RUN_DONE model={args.model} first={result['first_energy_per_site']:.8f} "
        f"final={result['final_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} "
        f"result={args.output / 'result.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
