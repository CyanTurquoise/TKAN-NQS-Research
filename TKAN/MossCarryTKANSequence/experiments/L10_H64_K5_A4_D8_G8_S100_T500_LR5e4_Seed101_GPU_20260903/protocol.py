"""Locked protocol for the exact-Moss-anchored Moss-carry TKAN sequence."""

EXACT_MOSS = "exact_moss"
TKAN_MEMORY_ONLY = "tkan_memory_only"
KAN_OUTPUT_ONLY = "kan_output_only"
FULL_HYBRID = "full_hybrid"
ARMS = (EXACT_MOSS, TKAN_MEMORY_ONLY, KAN_OUTPUT_ONLY, FULL_HYBRID)


EXPERIMENT = "moss_carry_tkan_sequence_l10_h64_seed101_gpu_20260903"
LATTICE_SIZE = 10
HIDDEN_UNITS = 64
NUM_BRANCHES = 5
BRANCH_INPUT_DIM = 4
BRANCH_OUTPUT_DIM = 8
GRID_SIZE = 8
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 10
EVALUATION_SAMPLES = 2000
EVALUATION_SEED = 1901
EXPECTED_PARAMETER_COUNT = 105_950
EXPECTED_NONTRAINABLE_PARAMETER_COUNT = 160

ARM_METADATA = {
    EXACT_MOSS: {
        "memory_mask": 0.0,
        "output_kan_mask": 0.0,
        "active_mechanism": "exact_Moss_equation_anchor",
    },
    TKAN_MEMORY_ONLY: {
        "memory_mask": 1.0,
        "output_kan_mask": 0.0,
        "active_mechanism": "zero_start_TKAN_memory_blend",
    },
    KAN_OUTPUT_ONLY: {
        "memory_mask": 0.0,
        "output_kan_mask": 1.0,
        "active_mechanism": "zero_start_KAN_output_logit_correction",
    },
    FULL_HYBRID: {
        "memory_mask": 1.0,
        "output_kan_mask": 1.0,
        "active_mechanism": "TKAN_memory_and_KAN_output",
    },
}


def experiment_protocol(arm, source_dependencies, initialization_metadata):
    num_spins = LATTICE_SIZE * LATTICE_SIZE
    num_bonds = 2 * num_spins
    return {
        "experiment": EXPERIMENT,
        "arm": arm,
        "model": "PeriodicMossCarryTKANNQS",
        **ARM_METADATA[arm],
        "arms": list(ARMS),
        "parent_sources_modified": False,
        "lattice_size": LATTICE_SIZE,
        "num_spins": num_spins,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg",
        "j": 1.0,
        "num_bonds": num_bonds,
        "hidden_units": HIDDEN_UNITS,
        "num_branches": NUM_BRANCHES,
        "branch_input_dim": BRANCH_INPUT_DIM,
        "branch_output_dim": BRANCH_OUTPUT_DIM,
        "grid_size": GRID_SIZE,
        "cell_state_routing": "one_global_snake_state",
        "branch_state_routing": "five_global_snake_states",
        "spatial_hidden_routing": "four_Moss_directional_slots",
        "samples_per_step": TRAIN_SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": None,
        "probability_clipping": False,
        "chunking": False,
        "local_energy_batching": "single_full_100_sample_by_200_bond_call",
        "connected_configurations_per_step": TRAIN_SAMPLES * num_bonds,
        "evaluation_samples": EVALUATION_SAMPLES,
        "evaluation_seed": EVALUATION_SEED,
        "evaluation_batching": "single_full_2000_sample_by_200_bond_call",
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "seed": SEED,
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "nontrainable_parameter_count": EXPECTED_NONTRAINABLE_PARAMETER_COUNT,
        "gain_initialization": 0.0,
        "historical_Moss_protocol_reproduced": False,
        "anchor_semantics": (
            "Moss equation and fresh Moss initialization under the common "
            "unclipped full-hybrid-compute Keras-3 harness"
        ),
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; the checkpoint and "
            "fresh evaluation are after update 500"
        ),
        "initialization_metadata": initialization_metadata,
        "source_dependencies": source_dependencies,
    }
