"""Run causal local-spin probability-logit residuals."""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from local_probability_model import build_model
from protocol import (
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


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
FULL_BATCH_SOURCE = (
    WORKSPACE
    / "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822"
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


full_batch_physics = load_module(
    "local_probability_full_batch_physics", FULL_BATCH_SOURCE / "physics.py"
)
full_batch_train = load_module(
    "local_probability_full_batch_train", FULL_BATCH_SOURCE / "train.py"
)
HeisenbergHamiltonian = full_batch_physics.HeisenbergHamiltonian
make_train_step = full_batch_train.make_train_step

FIELDNAMES = (
    "step",
    "energy_per_site",
    "energy_std_per_site",
    "energy_imaginary_per_site",
    "loss",
    "mean_log_probability",
    "learning_rate",
    "step_seconds",
)

SOURCE_ROLES = {
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py": (
        "unchanged parent snake NQS and Option-5 model"
    ),
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/experimental_tkan.py": (
        "unchanged parent TKAN cell and SineKAN branches"
    ),
    "TKAN/TKAN_NQS/Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825/vertical_hidden_model.py": (
        "unchanged best bare fixed vertical-hidden model"
    ),
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": (
        "unchanged full-batch Heisenberg local energy"
    ),
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": (
        "unchanged full-batch VMC update"
    ),
    "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825/wide_sinekan/training.csv": (
        "locked parent Option-5 trajectory"
    ),
    "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825/wide_sinekan/result.json": (
        "locked parent Option-5 result"
    ),
    "TKAN/TKAN_NQS/Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_vertical_hidden_l10_h128_s100_t500_seed101_no_chunk_20260825/training.csv": (
        "locked fixed vertical-hidden trajectory"
    ),
    "TKAN/TKAN_NQS/Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_vertical_hidden_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json": (
        "locked fixed vertical-hidden result"
    ),
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/training.csv": (
        "locked bare Moss trajectory"
    ),
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/result.json": (
        "locked bare Moss result"
    ),
    "TKAN/TKAN_NQS/Option05_ContextAwareKANBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/context_branch_model.py": (
        "unchanged previous-winner model"
    ),
    "TKAN/TKAN_NQS/Option05_ContextAwareKANBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_context_aware_kan_branches_l10_h128_s100_t500_seed101_no_chunk_20260825/training.csv": (
        "locked previous-winner trajectory"
    ),
    "TKAN/TKAN_NQS/Option05_ContextAwareKANBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_context_aware_kan_branches_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json": (
        "locked previous-winner result"
    ),
    "TKAN/TKAN_NQS/Option05_KANCandidateCoupling_L10_H128_S100_T500_Seed101_NoChunk_20260825/kan_candidate_model.py": (
        "unchanged scalar-coupling winner source"
    ),
    "TKAN/TKAN_NQS/Option05_KANCandidateCoupling_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_kan_candidate_coupling_l10_h128_s100_t500_seed101_no_chunk_20260825/training.csv": (
        "locked scalar-coupling winner trajectory"
    ),
    "TKAN/TKAN_NQS/Option05_KANCandidateCoupling_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_kan_candidate_coupling_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json": (
        "locked scalar-coupling winner result"
    ),
    "TKAN/TKAN_NQS/Option05_KANCellWriteResidual_L10_H128_S100_T500_Seed101_NoChunk_20260825/cell_write_model.py": (
        "unchanged signed-cell-write winner source"
    ),
    "TKAN/TKAN_NQS/Option05_KANCellWriteResidual_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_kan_cell_write_residual_l10_h128_s100_t500_seed101_no_chunk_20260825/training.csv": (
        "locked signed-cell-write winner trajectory"
    ),
    "TKAN/TKAN_NQS/Option05_KANCellWriteResidual_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_kan_cell_write_residual_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json": (
        "locked signed-cell-write winner result"
    ),
    "TKAN/TKAN_NQS/Option05_DirectionalVerticalSpinBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/vertical_spin_branch_model.py": (
        "unchanged upper-spin branch winner source"
    ),
    "TKAN/TKAN_NQS/Option05_DirectionalVerticalSpinBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_directional_vertical_spin_branches_l10_h128_s100_t500_seed101_no_chunk_20260825/training.csv": (
        "locked upper-spin branch winner trajectory"
    ),
    "TKAN/TKAN_NQS/Option05_DirectionalVerticalSpinBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_directional_vertical_spin_branches_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json": (
        "locked upper-spin branch winner result"
    ),
    "TKAN/TKAN_NQS/Option05_RowTurnSpinReset_L10_H128_S100_T500_Seed101_NoChunk_20260826/row_turn_spin_model.py": "unchanged row-turn winner source",
    "TKAN/TKAN_NQS/Option05_CausalPeriodicSpinPaths_L10_H128_S100_T500_Seed101_NoChunk_20260826/periodic_spin_models.py": "unchanged periodic spin-path source",
    "TKAN/TKAN_NQS/Option05_CausalPeriodicSpinPaths_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_causal_periodic_spin_paths_l10_h128_s100_t500_seed101_no_chunk_20260826/vertical_wrap_spin/training.csv": "locked vertical-wrap-spin trajectory",
    "TKAN/TKAN_NQS/Option05_CausalPeriodicSpinPaths_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_causal_periodic_spin_paths_l10_h128_s100_t500_seed101_no_chunk_20260826/vertical_wrap_spin/result.json": "locked vertical-wrap-spin result",
    "TKAN/TKAN_NQS/Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826/vertical_wrap_hidden_model.py": "unchanged current-winner source",
    "TKAN/TKAN_NQS/Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_vertical_wrap_spin_hidden_l10_h128_s100_t500_seed101_no_chunk_20260826/training.csv": "locked current-winner trajectory",
    "TKAN/TKAN_NQS/Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_vertical_wrap_spin_hidden_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json": "locked current-winner result",
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/init_models.py": "unchanged 0.12x model source",
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_probability_head_init_fine_l10_h128_s100_t500_seed101_no_chunk_20260826/twelve_hundredths_probability_head/training.csv": "locked 0.12x trajectory",
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_probability_head_init_fine_l10_h128_s100_t500_seed101_no_chunk_20260826/twelve_hundredths_probability_head/result.json": "locked 0.12x result",
}

EXPERIMENT_SOURCE_ROLES = {
    "TKAN/TKAN_NQS/Option05_LocalProbabilityResiduals_L10_H128_S100_T500_Seed101_NoChunk_20260826/local_probability_model.py": (
        "executed local probability-residual model"
    ),
    "TKAN/TKAN_NQS/Option05_LocalProbabilityResiduals_L10_H128_S100_T500_Seed101_NoChunk_20260826/protocol.py": (
        "executed locked protocol"
    ),
    "TKAN/TKAN_NQS/Option05_LocalProbabilityResiduals_L10_H128_S100_T500_Seed101_NoChunk_20260826/run_experiment.py": (
        "executed full-batch runner"
    ),
    "TKAN/TKAN_NQS/Option05_LocalProbabilityResiduals_L10_H128_S100_T500_Seed101_NoChunk_20260826/LITERATURE_RATIONALE.md": (
        "verified literature and transfer boundaries"
    ),
}


def verified_sources():
    sources = {}
    for relative_path, expected in EXPECTED_SOURCE_HASHES.items():
        observed = hashlib.sha256((WORKSPACE / relative_path).read_bytes()).hexdigest()
        if observed != expected:
            raise RuntimeError(
                f"source hash mismatch for {relative_path}: "
                f"expected {expected}, observed {observed}"
            )
        sources[relative_path] = {
            "sha256": observed,
            "role": SOURCE_ROLES[relative_path],
            "verification": "matched_predeclared_sha256",
        }
    for relative_path, role in EXPERIMENT_SOURCE_ROLES.items():
        sources[relative_path] = {
            "sha256": hashlib.sha256(
                (WORKSPACE / relative_path).read_bytes()
            ).hexdigest(),
            "role": role,
            "verification": "recorded_at_launch",
        }
    return sources


def configure_gpu():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or "," in visible:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must name exactly one GPU")
    physical = tf.config.list_physical_devices("GPU")
    if len(physical) != 1:
        raise RuntimeError(f"expected exactly one visible GPU, observed {physical}")
    tf.config.experimental.set_memory_growth(physical[0], True)
    return visible, physical


def finite_preflight(model):
    samples = model.sample(2)
    log_probabilities, log_amplitudes = model.log_probsamps(samples)
    if not np.all(np.isfinite(log_probabilities.numpy())):
        raise RuntimeError("non-finite preflight log probabilities")
    if not np.all(np.isfinite(log_amplitudes.numpy())):
        raise RuntimeError("non-finite preflight log amplitudes")
    return samples


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--print-every", type=int, default=PRINT_EVERY)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True)
    started_at = datetime.now().astimezone()
    wall_started = time.perf_counter()
    visible_gpu, physical_gpus = configure_gpu()
    sources = verified_sources()

    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)
    model = build_model(LATTICE_SIZE, UNITS, SEED)
    preflight_samples = finite_preflight(model)
    if model.parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_PARAMETER_COUNT} parameters, "
            f"observed {model.parameter_count}"
        )

    hamiltonian = HeisenbergHamiltonian(LATTICE_SIZE)
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
    train_step = make_train_step(
        model,
        hamiltonian,
        optimizer,
        samples_per_step=TRAIN_SAMPLES,
    )
    protocol = experiment_protocol(sources)
    protocol.update(
        {
            "started_at": started_at.isoformat(),
            "python_version": sys.version.split()[0],
            "tensorflow_version": tf.__version__,
            "keras_version": keras.__version__,
            "cuda_visible_devices": visible_gpu,
            "visible_gpus": [device.name for device in physical_gpus],
            "print_every": args.print_every,
        }
    )
    with (args.output / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)

    print(
        f"RUN_START model=option05_local_probability_residuals "
        f"L={LATTICE_SIZE} H={UNITS} steps={STEPS} samples={TRAIN_SAMPLES} "
        f"lr={LEARNING_RATE} seed={SEED} parameters={model.parameter_count} "
        f"marshall=False full_batch=True gpus={physical_gpus}",
        flush=True,
    )

    rows = []
    training_started = time.perf_counter()
    with (args.output / "training.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        handle.flush()
        for step in range(1, STEPS + 1):
            step_started = time.perf_counter()
            loss, mean_energy, std_energy, imaginary_energy, mean_log_probability = (
                train_step()
            )
            row = {
                "step": step,
                "energy_per_site": float(mean_energy.numpy()) / model.num_spins,
                "energy_std_per_site": float(std_energy.numpy()) / model.num_spins,
                "energy_imaginary_per_site": float(imaginary_energy.numpy())
                / model.num_spins,
                "loss": float(loss.numpy()),
                "mean_log_probability": float(mean_log_probability.numpy()),
                "learning_rate": float(optimizer.learning_rate.numpy()),
                "step_seconds": time.perf_counter() - step_started,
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
    training_wall_seconds = time.perf_counter() - training_started

    checkpoint_dir = args.output / "checkpoint"
    checkpoint_dir.mkdir()
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer).write(
        str(checkpoint_dir / "model")
    )
    energies = np.asarray([row["energy_per_site"] for row in rows], np.float64)
    log_probabilities = np.asarray(
        [row["mean_log_probability"] for row in rows], np.float64
    )
    step_seconds = np.asarray([row["step_seconds"] for row in rows], np.float64)
    result = {
        **protocol,
        "training_rows": len(rows),
        "preflight_sample_shape": list(preflight_samples.shape),
        "first_energy_per_site": float(energies[0]),
        "final_energy_per_site": float(energies[-1]),
        "best_energy_per_site": float(np.min(energies)),
        "best_energy_step": int(np.argmin(energies) + 1),
        "last_10_mean_energy_per_site": float(np.mean(energies[-10:])),
        "last_20_mean_energy_per_site": float(np.mean(energies[-20:])),
        "final_minus_first_energy_per_site": float(energies[-1] - energies[0]),
        "final_sampled_entropy_proxy_nats": float(-log_probabilities[-1]),
        "last_10_mean_sampled_entropy_proxy_nats": float(
            -np.mean(log_probabilities[-10:])
        ),
        "training_seconds": float(np.sum(step_seconds)),
        "training_wall_seconds": float(training_wall_seconds),
        "first_step_seconds": float(step_seconds[0]),
        "post_trace_median_step_seconds": float(np.median(step_seconds[1:])),
        "wall_seconds": float(time.perf_counter() - wall_started),
        "finished_at": datetime.now().astimezone().isoformat(),
        "checkpoint": checkpoint,
        "final_candidate_kan_scale": float(
            model.cell.candidate_kan_scale.numpy()
        ),
        "final_kan_cell_write_scale": float(
            model.cell.kan_cell_write_scale.numpy()
        ),
        "final_vertical_wrap_hidden_scale": (
            model.cell.branch_vertical_wrap_hidden_scale.numpy().tolist()
        ),
        "final_horizontal_probability_residual": model.horizontal_probability_residual.kernel.numpy().tolist(),
        "final_vertical_probability_residual": model.vertical_probability_residual.kernel.numpy().tolist(),
        "final_wrap_probability_residual": model.wrap_probability_residual.kernel.numpy().tolist(),
        "trainable_variable_devices": sorted(
            {variable.value.device for variable in model.trainable_variables}
        ),
    }
    result["beat_previous_winner"] = (
        result["last_10_mean_energy_per_site"]
        < protocol["advance_gate"]["beat_previous_winner"]
    )
    result["stage1_gate_beat_moss"] = (
        result["last_10_mean_energy_per_site"]
        < protocol["advance_gate"]["complete_stage1_beat_moss"]
    )
    with (args.output / "result.json").open("x") as handle:
        json.dump(result, handle, indent=2)

    print(
        f"RUN_DONE final={result['final_energy_per_site']:.8f} "
        f"last10={result['last_10_mean_energy_per_site']:.8f} "
        f"best={result['best_energy_per_site']:.8f} "
        f"beat_previous_winner={result['beat_previous_winner']} "
        f"beat_moss={result['stage1_gate_beat_moss']} "
        f"training_seconds={result['training_seconds']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
