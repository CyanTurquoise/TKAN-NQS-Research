"""Run unconstrained complex H=128 baseline/zero/Neel/stripe arms."""

import argparse
import csv
import json
import time
from pathlib import Path

import tensorflow as tf

from evaluate import evaluate
from model import PeriodicRNN
from physics import HeisenbergHamiltonian
from protocol import (
    ADAPTER_HIDDEN,
    ARMS,
    BOND_CHUNK,
    EVALUATION_CHUNKS,
    EVALUATION_SAMPLES,
    FULL_SIZES,
    INITIAL_SEEDS,
    L6_INITIAL_LEARNING_RATE,
    NUM_ENERGY_CHUNKS,
    PRINT_EVERY,
    RESIDUAL_INIT,
    STAGE_STEPS,
    TRAIN_SAMPLES,
    TRANSFER_LEARNING_RATE,
    UNITS,
    l6_learning_rate,
)
from train import best_energy, train_steps


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_l6_preparation(model, hamiltonian, args):
    optimizer = tf.keras.optimizers.Adam(L6_INITIAL_LEARNING_RATE)
    rows = train_steps(
        model,
        hamiltonian,
        optimizer,
        STAGE_STEPS[6],
        samples_per_step=args.samples,
        energy_sample_chunk=args.energy_sample_chunk,
        learning_rate=l6_learning_rate,
        print_every=args.print_every,
    )
    return optimizer, rows


def run_chain(arm, seed, args, output_root):
    model = PeriodicRNN(
        args.sizes[0],
        arm=arm,
        units=args.units,
        adapter_hidden=args.adapter_hidden,
        residual_init=args.residual_init,
        seed=seed,
    )
    print(
        f"arm={arm} seed={seed} parameters={model.parameter_count}",
        flush=True,
    )
    summary_rows = []
    curve_rows = []

    for lattice_size in args.sizes:
        model.set_lattice(lattice_size)
        hamiltonian = HeisenbergHamiltonian(lattice_size, args.bond_chunk)
        started = time.time()

        if args.steps is None and lattice_size == 6:
            optimizer, stage_rows = run_l6_preparation(model, hamiltonian, args)
        else:
            stage_steps = STAGE_STEPS[lattice_size] if args.steps is None else args.steps
            optimizer = tf.keras.optimizers.Adam(args.learning_rate)
            stage_rows = train_steps(
                model,
                hamiltonian,
                optimizer,
                stage_steps,
                samples_per_step=args.samples,
                energy_sample_chunk=args.energy_sample_chunk,
                learning_rate=lambda step: args.learning_rate,
                print_every=args.print_every,
            )

        for row in stage_rows:
            row.update({"arm": arm, "seed": seed, "lattice_size": lattice_size})
        curve_rows.extend(stage_rows)

        evaluation = evaluate(
            model,
            hamiltonian,
            num_samples=args.eval_samples,
            sample_chunk=(
                EVALUATION_CHUNKS[lattice_size]
                if args.eval_chunk is None
                else args.eval_chunk
            ),
        )
        stage_seconds = time.time() - started
        stage_summary = {
            "arm": arm,
            "seed": seed,
            "lattice_size": lattice_size,
            "units": args.units,
            "parameters": model.parameter_count,
            "steps": len(stage_rows),
            "best_train_energy_per_site": best_energy(stage_rows),
            "final_train_energy_per_site": stage_rows[-1]["energy_per_site"],
            **evaluation,
            "stage_seconds": stage_seconds,
        }
        summary_rows.append(stage_summary)
        print(
            f"arm={arm} seed={seed} L={lattice_size} "
            f"eval_E/site={evaluation['energy_per_site']:.8f} "
            f"Im(E)/site={evaluation['energy_imaginary_per_site']:.3e}",
            flush=True,
        )

        checkpoint_dir = output_root / "checkpoints" / f"{arm}_seed{seed}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        tf.train.Checkpoint(model=model, optimizer=optimizer).write(
            str(checkpoint_dir / f"L{lattice_size}")
        )

    chain_name = f"{arm}_seed{seed}"
    write_csv(output_root / f"{chain_name}_training.csv", curve_rows)
    write_csv(output_root / f"{chain_name}_evaluation.csv", summary_rows)
    return summary_rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(INITIAL_SEEDS))
    parser.add_argument("--sizes", nargs="+", type=int, default=list(FULL_SIZES))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--units", type=int, default=UNITS)
    parser.add_argument("--adapter-hidden", type=int, default=ADAPTER_HIDDEN)
    parser.add_argument("--residual-init", type=float, default=RESIDUAL_INIT)
    parser.add_argument("--samples", type=int, default=TRAIN_SAMPLES)
    parser.add_argument(
        "--energy-sample-chunk",
        type=int,
        default=TRAIN_SAMPLES // NUM_ENERGY_CHUNKS,
    )
    parser.add_argument("--bond-chunk", type=int, default=BOND_CHUNK)
    parser.add_argument("--learning-rate", type=float, default=TRANSFER_LEARNING_RATE)
    parser.add_argument("--eval-samples", type=int, default=EVALUATION_SAMPLES)
    parser.add_argument("--eval-chunk", type=int)
    parser.add_argument("--print-every", type=int, default=PRINT_EVERY)
    parser.add_argument("--output", type=Path, default=Path("results"))
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for seed in args.seeds:
        for arm in args.arms:
            all_rows.extend(run_chain(arm, seed, args, args.output))
    write_csv(args.output / "all_evaluations.csv", all_rows)
    with (args.output / "all_evaluations.json").open("w") as handle:
        json.dump(all_rows, handle, indent=2)


if __name__ == "__main__":
    main()
