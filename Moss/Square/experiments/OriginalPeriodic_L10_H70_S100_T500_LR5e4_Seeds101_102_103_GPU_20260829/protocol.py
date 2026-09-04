"""Locked protocol for the three-seed original Moss periodic H=70 baseline."""

LATTICE_SIZE = 10
HIDDEN_UNITS = 70
SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEEDS = (101, 102, 103)
PARAMETER_COUNT = 12 * HIDDEN_UNITS**2 + 22 * HIDDEN_UNITS + 4


def experiment_protocol(source_dependencies, seed):
    if seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}, received {seed}")
    return {
        "experiment": "original_moss_periodic_l10_h70_s100_t500_lr5e4_seeds101_102_103_gpu_20260829",
        "model": "Moss/Square periodic_cMDRNNWavefunction with MDPeriodic",
        "source_model_modified": False,
        "source_copy_runtime_compatibility": "TF_USE_LEGACY_KERAS=1; no source patch",
        "lattice_size_x": LATTICE_SIZE,
        "lattice_size_y": LATTICE_SIZE,
        "num_spins": LATTICE_SIZE**2,
        "boundary_condition": "periodic",
        "hamiltonian": "nearest-neighbour square AF Heisenberg",
        "coupling_j": 1.0,
        "num_bonds": 2 * LATTICE_SIZE**2,
        "rnn_cell": "MDPeriodic",
        "hidden_units": HIDDEN_UNITS,
        "samples_per_step": SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": [-10.0, 10.0],
        "seed_count": len(SEEDS),
        "planned_seeds": list(SEEDS),
        "seed": seed,
        "parameter_formula": "12*H^2 + 22*H + 4",
        "expected_parameter_count": PARAMETER_COUNT,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "annealing": False,
        "temperature": 0.0,
        "probability_clip": [1e-10, 1.0],
        "local_energy_batching": "all 100 samples by all 200 bonds",
        "connected_configurations_per_step": SAMPLES * 2 * LATTICE_SIZE**2,
        "energy_row_semantics": (
            "row k is the local-energy sample used by optimizer update k; "
            "the final checkpoint is after update 500"
        ),
        "independent_post_checkpoint_evaluation": False,
        "source_dependencies": source_dependencies,
    }
