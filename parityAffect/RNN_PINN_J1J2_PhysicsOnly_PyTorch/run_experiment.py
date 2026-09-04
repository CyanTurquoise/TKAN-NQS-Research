"""Run the isolated PyTorch coupling-conditioned J1-J2 RNN-PINN experiment."""

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import evaluate_conditions
from model import PeriodicRNN
from physics import J1J2Hamiltonian
from train import train_steps


ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lattice-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--units", type=int, default=128)
    parser.add_argument("--coupling-context", type=int, default=16)
    parser.add_argument("--residual-init", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=991)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--energy-sample-chunk", type=int, default=100)
    parser.add_argument("--bond-chunk", type=int, default=32)
    parser.add_argument("--couplings", nargs="+", type=float, default=[0.0, 0.5])
    parser.add_argument("--variance-weight", type=float, default=0.01)
    parser.add_argument("--gradient-weight", type=float, default=0.001)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--eval-samples", type=int, default=10000)
    parser.add_argument("--eval-chunk", type=int, default=100)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--initialization",
        type=Path,
        default=ROOT / "tf_initialization_seed991.npz",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    torch.cuda.reset_peak_memory_stats(device)

    model = PeriodicRNN(
        args.lattice_size,
        units=args.units,
        coupling_context=args.coupling_context,
        residual_init=args.residual_init,
        seed=args.seed,
    )
    model.load_tensorflow_initialization(args.initialization)
    model.to(device)
    hamiltonian = J1J2Hamiltonian(args.lattice_size, args.bond_chunk)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    g_unique = torch.tensor(args.couplings, dtype=torch.float32, device=device)
    initialization_sha256 = hashlib.sha256(args.initialization.read_bytes()).hexdigest()

    protocol = {
        "model": "coupling_conditioned_periodic_rnn",
        "framework": f"pytorch_{torch.__version__}",
        "probability_parameterization": "log_softmax",
        "phase_parameterization": "linear_phase_head",
        "hamiltonian": "square_j1_j2",
        "j1": 1.0,
        "couplings": args.couplings,
        "units": args.units,
        "samples": args.samples,
        "energy_sample_chunk": args.energy_sample_chunk,
        "bond_chunk": args.bond_chunk,
        "variance_weight": args.variance_weight,
        "gradient_weight": args.gradient_weight,
        "learning_rate": args.learning_rate,
        "eval_samples_per_coupling": args.eval_samples,
        "eval_chunk": args.eval_chunk,
        "dmrg_loss_enabled": False,
        "apply_ms": False,
        "h_symmetries": False,
        "l_symmetries": False,
        "seed": args.seed,
        "initialization": str(args.initialization),
        "initialization_sha256": initialization_sha256,
    }
    with (args.output / "protocol.json").open("w") as handle:
        json.dump(protocol, handle, indent=2)

    print(
        f"PINN_TORCH_START L={args.lattice_size} H={args.units} "
        f"samples={args.samples} couplings={args.couplings} "
        f"parameters={model.parameter_count} device={device} "
        f"gpu={torch.cuda.get_device_name(device)}",
        flush=True,
    )
    training_rows = train_steps(
        model,
        hamiltonian,
        optimizer,
        g_unique,
        args.steps,
        samples_per_step=args.samples,
        energy_sample_chunk=args.energy_sample_chunk,
        variance_weight=args.variance_weight,
        gradient_weight=args.gradient_weight,
        print_every=args.print_every,
    )
    training_resources = {
        "cuda_max_memory_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "cuda_max_memory_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
    write_csv(args.output / "training.csv", training_rows)
    with (args.output / "training_resources.json").open("w") as handle:
        json.dump(training_resources, handle, indent=2)
    checkpoint_path = args.output / "checkpoint.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": args.steps,
            "protocol": protocol,
        },
        checkpoint_path,
    )
    print(f"PINN_TORCH_TRAINING_DONE checkpoint={checkpoint_path}", flush=True)

    evaluation_rows = evaluate_conditions(
        model,
        hamiltonian,
        args.couplings,
        num_samples=args.eval_samples,
        sample_chunk=args.eval_chunk,
    )
    write_csv(args.output / "evaluation.csv", evaluation_rows)
    result = {
        **protocol,
        "lattice_size": args.lattice_size,
        "parameters": model.parameter_count,
        "steps": args.steps,
        "final_training": training_rows[-1],
        "evaluation": evaluation_rows,
        "training_resources": training_resources,
        "checkpoint": str(checkpoint_path),
        "wall_seconds": time.time() - started,
    }
    with (args.output / "result.json").open("w") as handle:
        json.dump(result, handle, indent=2)

    for row in evaluation_rows:
        print(
            f"PINN_TORCH_EVAL g={row['coupling']:.6f} "
            f"E/site={row['energy_per_site']:.8f} "
            f"stderr/site={row['energy_stderr_per_site']:.8f} "
            f"variance/site={row['complex_variance_per_site']:.8f}",
            flush=True,
        )
    print(f"PINN_TORCH_DONE result={args.output / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
