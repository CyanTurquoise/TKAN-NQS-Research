"""Locked protocol for the SineGRU nested factor-isolation sequence."""

AFFINE_NO_Q = "affine_no_q"
CANDIDATE_KAN_NO_Q = "candidate_kan_no_q"
CANDIDATE_KAN_Q = "candidate_kan_q"
FULL_SINEGRU_Q = "full_sinegru_q"
ARMS = (AFFINE_NO_Q, CANDIDATE_KAN_NO_Q, CANDIDATE_KAN_Q, FULL_SINEGRU_Q)
PARAMETER_COUNTS = {
    AFFINE_NO_Q: 50_564,
    CANDIDATE_KAN_NO_Q: 54_252,
    CANDIDATE_KAN_Q: 54_492,
    FULL_SINEGRU_Q: 56_540,
}
ARM_METADATA = {
    AFFINE_NO_Q: {
        "sequence_index": 0,
        "candidate_spin_path": "direct_affine",
        "update_spin_path": "direct_affine",
        "global_q": False,
        "predecessor": None,
        "isolated_transition": "shared_harness_affine_start",
    },
    CANDIDATE_KAN_NO_Q: {
        "sequence_index": 1,
        "candidate_spin_path": "five_stateless_SineKAN_branches",
        "update_spin_path": "direct_affine",
        "global_q": False,
        "predecessor": AFFINE_NO_Q,
        "isolated_transition": "add_candidate_SineKAN",
    },
    CANDIDATE_KAN_Q: {
        "sequence_index": 2,
        "candidate_spin_path": "five_recurrent_SineKAN_branches",
        "update_spin_path": "direct_affine",
        "global_q": True,
        "predecessor": CANDIDATE_KAN_NO_Q,
        "isolated_transition": "add_global_q_recurrence",
    },
    FULL_SINEGRU_Q: {
        "sequence_index": 3,
        "candidate_spin_path": "five_recurrent_SineKAN_branches",
        "update_spin_path": "same_five_branch_context",
        "global_q": True,
        "predecessor": CANDIDATE_KAN_Q,
        "isolated_transition": "route_SineKAN_context_to_update_gate",
    },
}

EXPERIMENT = "sinegru_factor_sequence_l10_h64_s100_t500_lr5e4_seed101_gpu_20260902"
LATTICE_SIZE = 10
HIDDEN_UNITS = 64
BRANCH_INPUT_DIM = 4
BRANCH_OUTPUT_DIM = 8
GRID_SIZE = 8
NUM_BRANCHES = 5
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 10


def experiment_protocol(
    arm,
    lattice_size,
    samples,
    steps,
    learning_rate,
    seed,
    source_dependencies,
):
    metadata = ARM_METADATA[arm]
    num_spins = lattice_size * lattice_size
    num_bonds = 2 * num_spins
    return {
        "experiment": EXPERIMENT,
        "arm": arm,
        "model": (
            "PeriodicSineGRUNQS"
            if arm == FULL_SINEGRU_Q
            else "PeriodicFactorSequenceNQS"
        ),
        **metadata,
        "factor_sequence": list(ARMS),
        "parent_sinegru_modified": False,
        "lattice_size": lattice_size,
        "num_spins": num_spins,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg",
        "j": 1.0,
        "num_bonds": num_bonds,
        "hidden_units": HIDDEN_UNITS,
        "branch_input_dim": BRANCH_INPUT_DIM,
        "branch_output_dim": BRANCH_OUTPUT_DIM,
        "grid_size": GRID_SIZE,
        "num_branches": NUM_BRANCHES,
        "samples_per_step": samples,
        "steps": steps,
        "learning_rate": learning_rate,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": None,
        "seed": seed,
        "parameter_count": PARAMETER_COUNTS[arm],
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "local_energy_batching": "all_samples_all_bonds",
        "connected_configurations_per_step": samples * num_bonds,
        "probability_clipping": False,
        "evaluation_performed": False,
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; the final row is before "
            "the final update and the checkpoint is after it"
        ),
        "source_dependencies": source_dependencies,
    }
