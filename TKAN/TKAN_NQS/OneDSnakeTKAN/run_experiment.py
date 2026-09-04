"""Run one fixed-system L=10 snake-TKAN variational Monte Carlo test."""

import argparse
import csv
import json
import time
from pathlib import Path

import tensorflow as tf

from evaluate import evaluate
from model import SnakeTKANNQS
from physics import HeisenbergHamiltonian, J1J2Hamiltonian
from protocol import (
    BOND_CHUNK,
    ENERGY_SAMPLE_CHUNK,
    EVALUATION_CHUNK,
    EVALUATION_SAMPLES,
    J2,
    LATTICE_SIZE,
    LEARNING_RATE,
    PRINT_EVERY,
    SEED,
    SUB_KAN_INPUT_DIM,
    SUB_KAN_OUTPUT_DIM,
    TEST_STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)
from train import best_energy, train_steps


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=("heisenberg", "j1j2"), required=True)
    parser.add_argument("--lattice-size", type=int, default=LATTICE_SIZE)
    parser.add_argument("--units", type=int, default=UNITS)
    parser.add_argument("--sub-kan-input-dim", type=int, default=SUB_KAN_INPUT_DIM)
    parser.add_argument("--sub-kan-output-dim", type=int, default=SUB_KAN_OUTPUT_DIM)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--steps", type=int, default=TEST_STEPS)
    parser.add_argument("--samples", type=int, default=TRAIN_SAMPLES)
    parser.add_argument("--energy-sample-chunk", type=int, default=ENERGY_SAMPLE_CHUNK)
    parser.add_argument("--bond-chunk", type=int, default=BOND_CHUNK)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--eval-samples", type=int, default=EVALUATION_SAMPLES)
    parser.add_argument("--eval-chunk", type=int, default=EVALUATION_CHUNK)
    parser.add_argument("--print-every", type=int, default=PRINT_EVERY)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    model = SnakeTKANNQS(
        args.lattice_size,
        units=args.units,
        sub_kan_input_dim=args.sub_kan_input_dim,
        sub_kan_output_dim=args.sub_kan_output_dim,
        seed=args.seed,
    )
    if args.system == "heisenberg":
        hamiltonian = HeisenbergHamiltonian(args.lattice_size, args.bond_chunk)
    else:
        hamiltonian = J1J2Hamiltonian(args.lattice_size, J2, args.bond_chunk)
    optimizer = tf.keras.optimizers.Adam(args.learning_rate)

    print(
        f"RUN_START system={args.system} L={args.lattice_size} H={args.units} "
        f"samples={args.samples} eval_samples={args.eval_samples} "
        f"parameters={model.parameter_count} "
        f"gpus={tf.config.list_physical_devices('GPU')}",
        flush=True,
    )
    training_rows = train_steps(
        model,
        hamiltonian,
        optimizer,
        args.steps,
        samples_per_step=args.samples,
        energy_sample_chunk=args.energy_sample_chunk,
        learning_rate=lambda step: args.learning_rate,
        print_every=args.print_every,
    )
    write_csv(args.output / "training.csv", training_rows)

    evaluation = evaluate(
        model,
        hamiltonian,
        num_samples=args.eval_samples,
        sample_chunk=args.eval_chunk,
    )
    write_csv(args.output / "evaluation.csv", [evaluation])

    checkpoint_dir = args.output / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer).write(
        str(checkpoint_dir / "model")
    )

    protocol = experiment_protocol(args.system, args.steps)
    protocol.update(
        {
            "lattice_size": args.lattice_size,
            "units": args.units,
            "sub_kan_input_dim": args.sub_kan_input_dim,
            "sub_kan_output_dim": args.sub_kan_output_dim,
            "seed": args.seed,
            "samples_per_step": args.samples,
            "energy_sample_chunk": args.energy_sample_chunk,
            "bond_chunk": args.bond_chunk,
            "learning_rate": args.learning_rate,
            "evaluation_samples": args.eval_samples,
            "evaluation_chunk": args.eval_chunk,
        }
    )
    with (args.output / "protocol.json").open("w") as handle:
        json.dump(protocol, handle, indent=2)

    result = {
        **protocol,
        "parameters": model.parameter_count,
        "best_training_energy_per_site": best_energy(training_rows),
        "final_training": training_rows[-1],
        "evaluation": evaluation,
        "checkpoint": checkpoint,
        "wall_seconds": time.time() - started,
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
    }
    with (args.output / "result.json").open("w") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"RUN_DONE system={args.system} eval_E/site={evaluation['energy_per_site']:.8f} "
        f"stderr/site={evaluation['energy_stderr_per_site']:.8f} "
        f"result={args.output / 'result.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
