"""Run the unchanged Moss Square RNN under the matched L10/H70 protocol."""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
MOSS_SQUARE = WORKSPACE / "Moss" / "Square"
sys.path.insert(0, str(MOSS_SQUARE))

from RNN import MDPeriodic, periodic_cMDRNNWavefunction  # noqa: E402
from energy import get_Heisenberg_Energy_Vectorized_square  # noqa: E402
from interactions import buildlattice_square  # noqa: E402

from protocol import (  # noqa: E402
    CHUNK_SIZE,
    EXPECTED_PARAMETER_COUNT,
    EXPECTED_SOURCE_HASHES,
    LATTICE_SIZE,
    LEARNING_RATE,
    PRINT_EVERY,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_source_dependencies():
    roles = {
        "Moss/Square/RNN.py": "unchanged periodic Moss RNN and MDPeriodic cell",
        "Moss/Square/energy.py": "unchanged vectorized square Heisenberg local energy",
        "Moss/Square/interactions.py": "unchanged periodic square bond builder",
        "Moss/Square/symmetries.py": "unchanged imported Moss symmetry definitions",
        "Moss/Square/train.py": "audited native optional chunk behavior",
    }
    dependencies = {}
    for relative_path, expected_hash in EXPECTED_SOURCE_HASHES.items():
        observed_hash = sha256(WORKSPACE / relative_path)
        if observed_hash != expected_hash:
            raise RuntimeError(
                f"source hash mismatch for {relative_path}: "
                f"expected {expected_hash}, observed {observed_hash}"
            )
        dependencies[relative_path] = {
            "sha256": observed_hash,
            "role": roles[relative_path],
        }
    return dependencies


def configure_gpu_memory_growth():
    physical_gpus = tf.config.list_physical_devices("GPU")
    for gpu in physical_gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    return physical_gpus


def make_model(lattice_size, units, seed):
    return periodic_cMDRNNWavefunction(
        systemsize_x=lattice_size,
        systemsize_y=lattice_size,
        units=units,
        local_hilbert_space=2,
        cell=MDPeriodic,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
        kernel_initializer="glorot_uniform",
        tf_dtype=tf.float32,
    )


def model_variables(model):
    return (
        list(model.rnn.trainable_variables)
        + list(model.dense.trainable_variables)
        + list(model.dense_phase.trainable_variables)
    )


def parameter_count(model):
    return sum(int(np.prod(variable.shape)) for variable in model_variables(model))


def native_preflight(model):
    samples = model.sample(2)
    log_probabilities, log_amplitudes = model.log_probsamps(
        samples,
        symmetrize=False,
        parity=False,
    )
    return samples, log_probabilities, log_amplitudes


def make_energy(model, lattice_size):
    interactions = buildlattice_square(
        lattice_size,
        lattice_size,
        bc="periodic",
    )
    energy = get_Heisenberg_Energy_Vectorized_square(
        1.0,
        interactions,
        model.log_probsamps,
        marshall_sign=False,
        symmetrize=False,
        parity=False,
        tf_dtype=tf.float32,
    )
    return interactions, energy


def make_train_step(model, energy, optimizer, samples_per_step):
    variables = model_variables(model)

    @tf.function
    def train_step():
        samples = model.sample(samples_per_step)
        with tf.GradientTape() as tape:
            log_probabilities, log_amplitudes = model.log_probsamps(
                samples,
                symmetrize=False,
                parity=False,
            )
            local_energies = tf.stop_gradient(energy(samples, log_amplitudes))
            cost_term_1 = tf.reduce_mean(
                tf.math.conj(log_amplitudes) * local_energies
            )
            cost_term_2 = (
                tf.reduce_mean(tf.math.conj(log_amplitudes))
                * tf.reduce_mean(local_energies)
            )
            loss = 2.0 * tf.math.real(cost_term_1 - cost_term_2)

        gradients = tape.gradient(loss, variables)
        gradients = [tf.clip_by_value(gradient, -10.0, 10.0) for gradient in gradients]
        optimizer.apply_gradients(zip(gradients, variables))
        return (
            loss,
            tf.reduce_mean(tf.math.real(local_energies)),
            tf.math.reduce_std(tf.math.real(local_energies)),
            tf.reduce_mean(tf.math.imag(local_energies)),
            tf.reduce_mean(log_probabilities),
        )

    return train_step


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lattice-size", type=int, default=LATTICE_SIZE)
    parser.add_argument("--units", type=int, default=UNITS)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--samples", type=int, default=TRAIN_SAMPLES)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--print-every", type=int, default=PRINT_EVERY)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if CHUNK_SIZE is not None:
        raise RuntimeError("this experiment contract requires chunking to be disabled")
    if tf.__version__ != "2.17.1":
        raise RuntimeError(
            f"the unchanged Moss source requires the isolated TensorFlow 2.17.1 "
            f"environment; observed TensorFlow {tf.__version__}"
        )

    args.output.mkdir(parents=True, exist_ok=True)
    run_started_at = datetime.now().astimezone()
    wall_started = time.time()
    physical_gpus = configure_gpu_memory_growth()
    source_dependencies = verified_source_dependencies()

    protocol = experiment_protocol(source_dependencies)
    protocol.update(
        {
            "experiment": (
                f"moss_square_bare_no_marshall_l{args.lattice_size}_h{args.units}_"
                f"s{args.samples}_t{args.steps}_seed{args.seed}_no_chunk"
            ),
            "lattice_size": args.lattice_size,
            "num_spins": args.lattice_size * args.lattice_size,
            "units": args.units,
            "samples_per_step": args.samples,
            "steps": args.steps,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "print_every": args.print_every,
            "energy_row_semantics": (
                f"row k is sampled before optimizer update k; row {args.steps} "
                f"is after {args.steps - 1} updates"
            ),
            "started_at": run_started_at.isoformat(),
            "tensorflow_version": tf.__version__,
            "visible_gpus": [device.name for device in physical_gpus],
        }
    )
    with (args.output / "protocol.json").open("w") as handle:
        json.dump(protocol, handle, indent=2)

    model = make_model(args.lattice_size, args.units, args.seed)
    preflight_samples, preflight_log_probabilities, preflight_log_amplitudes = (
        native_preflight(model)
    )
    if not np.all(np.isfinite(preflight_log_probabilities.numpy())):
        raise RuntimeError("non-finite Moss preflight log probabilities")
    if not np.all(np.isfinite(preflight_log_amplitudes.numpy())):
        raise RuntimeError("non-finite Moss preflight log amplitudes")

    interactions, energy = make_energy(model, args.lattice_size)
    optimizer = tf.keras.optimizers.Adam(args.learning_rate)
    train_step = make_train_step(model, energy, optimizer, args.samples)
    count = parameter_count(model)
    if args.units == UNITS and count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_PARAMETER_COUNT} trainable parameters for H={UNITS}, "
            f"observed {count}"
        )

    print(
        f"RUN_START model=moss_periodic L={args.lattice_size} H={args.units} "
        f"steps={args.steps} samples={args.samples} lr={args.learning_rate} "
        f"seed={args.seed} chunk_size={CHUNK_SIZE} interactions={len(interactions)} "
        f"parameters={count} gpus={physical_gpus}",
        flush=True,
    )

    fieldnames = (
        "step",
        "energy_per_site",
        "energy_std_per_site",
        "energy_imaginary_per_site",
        "loss",
        "mean_log_probability",
        "learning_rate",
        "step_seconds",
    )
    rows = []
    training_started = time.time()
    with (args.output / "training.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        handle.flush()
        for step in range(1, args.steps + 1):
            step_started = time.time()
            loss, mean_energy, std_energy, imaginary_energy, mean_log_probability = (
                train_step()
            )
            row = {
                "step": step,
                "energy_per_site": float(mean_energy.numpy()) / protocol["num_spins"],
                "energy_std_per_site": float(std_energy.numpy()) / protocol["num_spins"],
                "energy_imaginary_per_site": (
                    float(imaginary_energy.numpy()) / protocol["num_spins"]
                ),
                "loss": float(loss.numpy()),
                "mean_log_probability": float(mean_log_probability.numpy()),
                "learning_rate": float(optimizer.learning_rate.numpy()),
                "step_seconds": time.time() - step_started,
            }
            rows.append(row)
            writer.writerow(row)
            handle.flush()
            if args.print_every and (step == 1 or step % args.print_every == 0):
                print(
                    f"step={step} E/site={row['energy_per_site']:.8f} "
                    f"Im(E)/site={row['energy_imaginary_per_site']:.3e} "
                    f"loss={row['loss']:.6f} seconds={row['step_seconds']:.3f}",
                    flush=True,
                )
    training_wall_seconds = time.time() - training_started

    checkpoint_dir = args.output / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.train.Checkpoint(
        rnn=model.rnn,
        probability_head=model.dense,
        phase_head=model.dense_phase,
        optimizer=optimizer,
    ).write(str(checkpoint_dir / "model"))

    energies = np.asarray([row["energy_per_site"] for row in rows], np.float64)
    result = {
        **protocol,
        "parameter_count": count,
        "interaction_count": len(interactions),
        "preflight_sample_shape": list(preflight_samples.shape),
        "training_rows": len(rows),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "final_minus_first_energy_per_site": float(energies[-1] - energies[0]),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "training_seconds": float(sum(row["step_seconds"] for row in rows)),
        "training_wall_seconds": training_wall_seconds,
        "wall_seconds": time.time() - wall_started,
        "finished_at": datetime.now().astimezone().isoformat(),
        "checkpoint": checkpoint,
        "trainable_variable_devices": sorted(
            {variable.device for variable in model_variables(model)}
        ),
    }
    with (args.output / "result.json").open("w") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"RUN_DONE first={result['first_energy_per_site']:.8f} "
        f"final={result['final_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} "
        f"training_seconds={result['training_seconds']:.3f} "
        f"result={args.output / 'result.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
