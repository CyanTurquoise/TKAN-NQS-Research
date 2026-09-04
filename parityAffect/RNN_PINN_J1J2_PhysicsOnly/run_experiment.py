"""Run the isolated coupling-conditioned J1-J2 RNN-PINN experiment."""

import argparse
import csv
import json
import time
from pathlib import Path

import tensorflow as tf

from evaluate import evaluate_conditions
from model import PeriodicRNN
from physics import J1J2Hamiltonian
from train import train_steps


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lattice-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--units", type=int, default=128)
    parser.add_argument("--adapter-hidden", type=int, default=139)
    parser.add_argument("--coupling-context", type=int, default=16)
    parser.add_argument("--residual-init", type=float, default=1e-3)
    parser.add_argument("--arm", default="baseline")
    parser.add_argument("--seed", type=int, default=991)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--energy-sample-chunk", type=int, default=2)
    parser.add_argument("--bond-chunk", type=int, default=32)
    parser.add_argument("--couplings", nargs="+", type=float, default=[0.0, 0.5])
    parser.add_argument("--variance-weight", type=float, default=0.01)
    parser.add_argument("--gradient-weight", type=float, default=0.001)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--eval-samples", type=int, default=100)
    parser.add_argument("--eval-chunk", type=int, default=2)
    parser.add_argument("--print-every", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    model = PeriodicRNN(
        args.lattice_size,
        arm=args.arm,
        units=args.units,
        adapter_hidden=args.adapter_hidden,
        coupling_context=args.coupling_context,
        residual_init=args.residual_init,
        seed=args.seed,
    )
    hamiltonian = J1J2Hamiltonian(args.lattice_size, args.bond_chunk)
    optimizer = tf.keras.optimizers.Adam(args.learning_rate)

    print(
        f"PINN_START L={args.lattice_size} H={args.units} samples={args.samples} "
        f"couplings={args.couplings} parameters={model.parameter_count} "
        f"gpus={tf.config.list_physical_devices('GPU')}",
        flush=True,
    )
    training_rows = train_steps(
        model,
        hamiltonian,
        optimizer,
        args.couplings,
        args.steps,
        samples_per_step=args.samples,
        energy_sample_chunk=args.energy_sample_chunk,
        variance_weight=args.variance_weight,
        gradient_weight=args.gradient_weight,
        print_every=args.print_every,
    )
    evaluation_rows = evaluate_conditions(
        model,
        hamiltonian,
        args.couplings,
        num_samples=args.eval_samples,
        sample_chunk=args.eval_chunk,
    )

    checkpoint_dir = args.output / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer).write(
        str(checkpoint_dir / "model")
    )
    write_csv(args.output / "training.csv", training_rows)
    write_csv(args.output / "evaluation.csv", evaluation_rows)

    protocol = {
        "model": "coupling_conditioned_periodic_rnn",
        "hamiltonian": "square_j1_j2",
        "j1": 1.0,
        "couplings": args.couplings,
        "units": args.units,
        "samples": args.samples,
        "energy_sample_chunk": args.energy_sample_chunk,
        "variance_weight": args.variance_weight,
        "gradient_weight": args.gradient_weight,
        "dmrg_loss_enabled": False,
        "apply_ms": False,
        "h_symmetries": False,
        "l_symmetries": False,
        "seed": args.seed,
    }
    with (args.output / "protocol.json").open("w") as handle:
        json.dump(protocol, handle, indent=2)

    result = {
        **protocol,
        "lattice_size": args.lattice_size,
        "parameters": model.parameter_count,
        "steps": args.steps,
        "final_training": training_rows[-1],
        "evaluation": evaluation_rows,
        "checkpoint": checkpoint,
        "wall_seconds": time.time() - started,
    }
    with (args.output / "result.json").open("w") as handle:
        json.dump(result, handle, indent=2)

    for row in evaluation_rows:
        print(
            f"PINN_EVAL g={row['coupling']:.6f} "
            f"E/site={row['energy_per_site']:.8f} "
            f"variance/site={row['complex_variance_per_site']:.8f}",
            flush=True,
        )
    print(f"PINN_DONE result={args.output / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
