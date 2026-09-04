"""Locked three-arm EKAN/TKAN variational Monte Carlo protocol."""


LATTICE_SIZE = 10
UNITS = 128
TRAIN_SAMPLES = 100
STEPS = 200
LEARNING_RATE = 5e-4
SEEDS = (101, 102, 103)
PRINT_EVERY = 1
J1 = 1.0
J2 = 0.0

MODEL_OPTION_ID = "option_05_wide_sine"
ARM_IDS = (
    "baseline_option05",
    "dropin_z2_ekan",
    "full_z2_ekan",
)
GRID_UPDATE_STEPS = ()
NUM_SPINS = LATTICE_SIZE * LATTICE_SIZE
NUM_BONDS = 2 * NUM_SPINS
CONNECTED_CONFIGURATIONS_PER_STEP = TRAIN_SAMPLES * NUM_BONDS
RESULT_SET_ID = "ekan_z2_staticgrid_option05_l10_h128_s100_t200_seeds101_103_20260824"
EXPECTED_PARAMETER_COUNTS = {
    "baseline_option05": {"raw": 57_828, "effective": 57_828},
    "dropin_z2_ekan": {"raw": 57_608, "effective": 56_978},
    "full_z2_ekan": {"raw": 57_608, "effective": 28_804},
}


ARM_CONFIGS = {
    "baseline_option05": {
        "model_class": "SnakeTKANOptionNQS",
        "sublayer": "five_independent_shallow_sine_branches",
        "symmetry_scope": "none",
        "grid_update_steps": (),
        "grid_update_variant": None,
    },
    "dropin_z2_ekan": {
        "model_class": "DropInZ2EKANTKANNQS",
        "sublayer": "five_independent_z2_ekan_branches",
        "symmetry_scope": "branch_only",
        "grid_update_steps": (),
        "grid_update_variant": "fixed_uniform_grid_no_training_updates",
    },
    "full_z2_ekan": {
        "model_class": "FullyZ2EquivariantEKANTKANNQS",
        "sublayer": "five_independent_z2_ekan_branches",
        "symmetry_scope": "full_global_spin_flip",
        "grid_update_steps": (),
        "grid_update_variant": "fixed_uniform_grid_no_training_updates",
    },
}


def experiment_protocol(
    arm_id,
    seed,
    model_class,
    parameter_count,
    effective_parameter_count,
    source_dependencies,
):
    arm = ARM_CONFIGS[arm_id]
    grid_steps = list(arm["grid_update_steps"])
    return {
        "experiment": RESULT_SET_ID,
        "arm_id": arm_id,
        "model_class": model_class,
        "model_option_id": MODEL_OPTION_ID if arm_id == "baseline_option05" else None,
        "structural_config": {
            "units": UNITS,
            "branch_count": 5,
            "branch_input_dimension": 4,
            "branch_output_dimension": 8,
            "sublayer": arm["sublayer"],
            "symmetry_group": "Z2" if arm_id != "baseline_option05" else None,
            "symmetry_scope": arm["symmetry_scope"],
            "ekan_grid_size": 3 if arm_id != "baseline_option05" else None,
            "ekan_spline_order": 3 if arm_id != "baseline_option05" else None,
            "ekan_grid_eps": 1.0 if arm_id != "baseline_option05" else None,
        },
        "lattice_size": LATTICE_SIZE,
        "num_spins": NUM_SPINS,
        "num_bonds": NUM_BONDS,
        "boundary_condition": "periodic",
        "hamiltonian": "square_j1_j2_heisenberg",
        "j1": J1,
        "j2": J2,
        "units": UNITS,
        "samples_per_step": TRAIN_SAMPLES,
        "sample_calls_per_step": 1,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "gradient_clipping": {
            "method": "elementwise_clip_by_value",
            "minimum": -10.0,
            "maximum": 10.0,
        },
        "seed": seed,
        "run_policy": "fresh_process_serial_execution",
        "local_energy_batching": "all_samples_all_bonds",
        "local_energy_model_calls_per_step": 1,
        "connected_configuration_shape_before_reshape": [
            TRAIN_SAMPLES,
            NUM_BONDS,
            NUM_SPINS,
        ],
        "connected_configuration_shape_after_reshape": [
            CONNECTED_CONFIGURATIONS_PER_STEP,
            NUM_SPINS,
        ],
        "connected_configurations_per_step": CONNECTED_CONFIGURATIONS_PER_STEP,
        "grid_update_steps": grid_steps,
        "grid_update_variant": arm["grid_update_variant"],
        "grid_update_uses_current_training_samples": bool(grid_steps),
        "print_every": PRINT_EVERY,
        "parameter_count": parameter_count,
        "effective_parameter_count": effective_parameter_count,
        "primary_metric": "trailing_10_mean_energy_per_site",
        "paired_unit": "seed",
        "evaluation_performed": False,
        "source_dependencies": source_dependencies,
    }
