"""Locked protocol for the two direct-directional GRU tests."""


DIRECT_GRU_H70 = "direct_gru_h70"
DIRECT_GRU_H60 = "direct_gru_h60"
ARMS = (DIRECT_GRU_H70, DIRECT_GRU_H60)
ARM_CONFIGS = {
    DIRECT_GRU_H70: {
        "cell": "MDDirectDirectionalGRU",
        "hidden_units": 70,
        "parameter_formula": "16*H^2+31*H+4",
        "parameter_count": 80_574,
        "nontrainable_count": 0,
        "comparison_role": "same_hidden_width_as_original_Moss_H70",
    },
    DIRECT_GRU_H60: {
        "cell": "MDDirectDirectionalGRU",
        "hidden_units": 60,
        "parameter_formula": "16*H^2+31*H+4",
        "parameter_count": 59_464,
        "nontrainable_count": 0,
        "comparison_role": "near_parameter_matched_to_original_Moss_H70",
    },
}

EXPERIMENT = "direct_directional_gru_l10_s100_t500_lr5e4_seed101_gpu_20260902"
LATTICE_SIZE = 10
SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101


def experiment_protocol(source_dependencies, arm):
    config = ARM_CONFIGS[arm]
    return {
        "experiment": EXPERIMENT,
        "arm": arm,
        "arm_order": list(ARMS),
        **config,
        "source_model_modified": True,
        "isolated_change": (
            "restore direct four-direction projections for update, reset, and "
            "candidate; use Wmerge only for carried content"
        ),
        "preserved_interface": "four_spin_inputs_and_four_hidden_states",
        "reset_application": "same H-dimensional reset applied separately to each directional state",
        "lattice_size_x": LATTICE_SIZE,
        "lattice_size_y": LATTICE_SIZE,
        "num_spins": LATTICE_SIZE**2,
        "boundary_condition": "periodic",
        "hamiltonian": "nearest-neighbour square AF Heisenberg",
        "coupling_j": 1.0,
        "num_bonds": 2 * LATTICE_SIZE**2,
        "samples_per_step": SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": [-10.0, 10.0],
        "seed_count": 1,
        "seed": SEED,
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
