"""Locked protocol for the Moss-interface normal-GRU/reset sequence."""


ORIGINAL_MOSS_H70 = "original_moss_h70"
NORMAL_GRU_H70 = "normal_gru_h70"
NORMAL_GRU_H91 = "normal_gru_h91"
SINE_RESET_GRU_H91 = "sine_reset_gru_h91"
ARMS = (ORIGINAL_MOSS_H70, NORMAL_GRU_H70, NORMAL_GRU_H91, SINE_RESET_GRU_H91)
ARM_CONFIGS = {
    ORIGINAL_MOSS_H70: {
        "cell": "MDPeriodic",
        "hidden_units": 70,
        "parameter_formula": "12*H^2+22*H+4",
        "parameter_count": 60_344,
        "nontrainable_count": 0,
        "comparison_role": "original_Moss_reference",
    },
    NORMAL_GRU_H70: {
        "cell": "MDStandardGRU",
        "hidden_units": 70,
        "parameter_formula": "7*H^2+31*H+4",
        "parameter_count": 36_474,
        "nontrainable_count": 0,
        "comparison_role": "same_width_conventional_GRU",
    },
    NORMAL_GRU_H91: {
        "cell": "MDStandardGRU",
        "hidden_units": 91,
        "parameter_formula": "7*H^2+31*H+4",
        "parameter_count": 60_792,
        "nontrainable_count": 0,
        "comparison_role": "near_parameter_matched_conventional_GRU",
    },
    SINE_RESET_GRU_H91: {
        "cell": "MDStandardGRUKANReset",
        "hidden_units": 91,
        "parameter_formula": "7*H^2+31*H+4+5280",
        "parameter_count": 66_072,
        "nontrainable_count": 160,
        "comparison_role": "zero_initialized_SineKAN_reset_correction",
    },
}

EXPERIMENT = "moss_interface_normal_gru_reset_sequence_l10_s100_t500_lr5e4_seed101_gpu_20260902"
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
        "preserved_interface": "four_spin_inputs_and_four_hidden_states",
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
