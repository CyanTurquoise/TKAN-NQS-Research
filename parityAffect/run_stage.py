"""Run one lattice stage and write the checkpoint used by the next stage."""

import argparse
import csv
import json
import time
from pathlib import Path

import tensorflow as tf

from evaluate import evaluate
from model import PeriodicRNN
from physics import HeisenbergHamiltonian
from protocol import L6_INITIAL_LEARNING_RATE, l6_learning_rate
from train import best_energy, train_steps


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_stage(args):
    stage_started = time.time()
    model = PeriodicRNN(
        args.lattice_size,
        arm=args.arm,
        units=args.units,
        adapter_hidden=args.adapter_hidden,
        residual_init=args.residual_init,
        seed=args.seed,
    )
    if args.previous_checkpoint:
        tf.train.Checkpoint(model=model).restore(args.previous_checkpoint)

    hamiltonian = HeisenbergHamiltonian(args.lattice_size, args.bond_chunk)
    if args.lattice_size == 6:
        optimizer = tf.keras.optimizers.Adam(L6_INITIAL_LEARNING_RATE)
        learning_rate = l6_learning_rate
    else:
        optimizer = tf.keras.optimizers.Adam(args.learning_rate)
        learning_rate = lambda step: args.learning_rate

    print(
        f"STAGE_START arm={args.arm} seed={args.seed} L={args.lattice_size} "
        f"steps={args.steps} parameters={model.parameter_count}",
        flush=True,
    )
    train_started = time.time()
    rows = train_steps(
        model,
        hamiltonian,
        optimizer,
        args.steps,
        samples_per_step=args.samples,
        energy_sample_chunk=args.energy_sample_chunk,
        learning_rate=learning_rate,
        print_every=args.print_every,
    )
    train_seconds = time.time() - train_started

    for row in rows:
        row.update(
            {
                "arm": args.arm,
                "seed": args.seed,
                "lattice_size": args.lattice_size,
            }
        )

    evaluation_started = time.time()
    evaluation = evaluate(
        model,
        hamiltonian,
        num_samples=args.eval_samples,
        sample_chunk=args.eval_chunk,
    )
    evaluation_seconds = time.time() - evaluation_started

    args.stage_output.mkdir(parents=True, exist_ok=True)
    args.checkpoint_prefix.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.train.Checkpoint(model=model).write(
        str(args.checkpoint_prefix)
    )
    write_csv(args.stage_output / "training.csv", rows)

    result = {
        "arm": args.arm,
        "seed": args.seed,
        "lattice_size": args.lattice_size,
        "units": args.units,
        "adapter_hidden": args.adapter_hidden,
        "parameters": model.parameter_count,
        "steps": len(rows),
        "samples_per_step": args.samples,
        "num_energy_chunks": args.samples // args.energy_sample_chunk,
        "learning_rate": (
            L6_INITIAL_LEARNING_RATE
            if args.lattice_size == 6
            else args.learning_rate
        ),
        "best_train_energy_per_site": best_energy(rows),
        "final_train_energy_per_site": rows[-1]["energy_per_site"],
        **evaluation,
        "previous_checkpoint": args.previous_checkpoint,
        "checkpoint": checkpoint,
        "train_seconds": train_seconds,
        "evaluation_seconds": evaluation_seconds,
        "stage_seconds": time.time() - stage_started,
    }
    with (args.stage_output / "stage_result.json").open("w") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"STAGE_DONE arm={args.arm} seed={args.seed} L={args.lattice_size} "
        f"eval_E/site={evaluation['energy_per_site']:.8f}",
        flush=True,
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lattice-size", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--units", type=int, required=True)
    parser.add_argument("--adapter-hidden", type=int, required=True)
    parser.add_argument("--residual-init", type=float, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--energy-sample-chunk", type=int, required=True)
    parser.add_argument("--bond-chunk", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--eval-samples", type=int, required=True)
    parser.add_argument("--eval-chunk", type=int, required=True)
    parser.add_argument("--print-every", type=int, required=True)
    parser.add_argument("--stage-output", type=Path, required=True)
    parser.add_argument("--checkpoint-prefix", type=Path, required=True)
    parser.add_argument("--previous-checkpoint", default="")
    return parser.parse_args()


if __name__ == "__main__":
    run_stage(parse_args())
