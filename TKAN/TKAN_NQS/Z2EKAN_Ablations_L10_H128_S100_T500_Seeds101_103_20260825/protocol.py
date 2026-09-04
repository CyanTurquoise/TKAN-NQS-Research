"""Locked seven-arm Z2-EKAN/TKAN ablation protocol."""


LATTICE_SIZE = 10
UNITS = 128
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEEDS = (101, 102, 103)
PRINT_EVERY = 1
J1 = 1.0
J2 = 0.0

ARM_IDS = (
    "original_bspline_1branch",
    "z2_1branch_dropin",
    "z2_1branch_full",
    "z2_5branch_full",
    "z2_5branch_layernorm",
    "z2_5branch_pure_basis",
    "z2_5branch_marshall",
)
GRID_UPDATE_STEPS = ()
NUM_SPINS = LATTICE_SIZE * LATTICE_SIZE
NUM_BONDS = 2 * NUM_SPINS
CONNECTED_CONFIGURATIONS_PER_STEP = TRAIN_SAMPLES * NUM_BONDS
RESULT_SET_ID = "z2ekan_ablations_l10_h128_s100_t500_seeds101_103_20260825"


ARM_CONFIGS = {
    "original_bspline_1branch": {
        "model_class": "SnakeTKANNQS",
        "branch_count": 1,
        "branch_input_dimension": 2,
        "branch_output_dimension": 2,
        "branch_transform": "original_kanlinear_bspline_plus_relu",
        "normalization": "original_kanlinear_layernorm",
        "symmetry_scope": "none",
        "initialization": "original",
        "phase_convention": "learned",
    },
    "z2_1branch_dropin": {
        "model_class": "AblationZ2TKANNQS",
        "branch_count": 1,
        "branch_input_dimension": 2,
        "branch_output_dimension": 2,
        "branch_transform": "z2_ekan_gated_bspline_plus_silu",
        "normalization": "none",
        "symmetry_scope": "branch_only",
        "initialization": "standard",
        "phase_convention": "learned",
    },
    "z2_1branch_full": {
        "model_class": "AblationZ2TKANNQS",
        "branch_count": 1,
        "branch_input_dimension": 2,
        "branch_output_dimension": 2,
        "branch_transform": "z2_ekan_gated_bspline_plus_silu",
        "normalization": "none",
        "symmetry_scope": "full_global_spin_flip",
        "initialization": "standard",
        "phase_convention": "learned",
    },
    "z2_5branch_full": {
        "model_class": "AblationZ2TKANNQS",
        "branch_count": 5,
        "branch_input_dimension": 4,
        "branch_output_dimension": 8,
        "branch_transform": "z2_ekan_gated_bspline_plus_silu",
        "normalization": "none",
        "symmetry_scope": "full_global_spin_flip",
        "initialization": "standard",
        "phase_convention": "learned",
    },
    "z2_5branch_layernorm": {
        "model_class": "AblationZ2TKANNQS",
        "branch_count": 5,
        "branch_input_dimension": 4,
        "branch_output_dimension": 8,
        "branch_transform": "z2_ekan_gated_bspline_plus_silu",
        "normalization": "z2_pair_layernorm",
        "symmetry_scope": "full_global_spin_flip",
        "initialization": "standard",
        "phase_convention": "learned",
    },
    "z2_5branch_pure_basis": {
        "model_class": "AblationZ2TKANNQS",
        "branch_count": 5,
        "branch_input_dimension": 4,
        "branch_output_dimension": 8,
        "branch_transform": "z2_ekan_ungated_bspline_plus_silu",
        "normalization": "none",
        "symmetry_scope": "full_global_spin_flip",
        "initialization": "standard",
        "phase_convention": "learned",
    },
    "z2_5branch_marshall": {
        "model_class": "AblationZ2TKANNQS",
        "branch_count": 5,
        "branch_input_dimension": 4,
        "branch_output_dimension": 8,
        "branch_transform": "z2_ekan_gated_bspline_plus_silu",
        "normalization": "none",
        "symmetry_scope": "full_global_spin_flip",
        "initialization": "standard",
        "phase_convention": "learned_plus_exact_marshall_checkerboard_phase",
    },
}


EXPECTED_PARAMETER_COUNTS = {
    "original_bspline_1branch": {"raw": 51_250, "effective": 51_250},
    "z2_1branch_dropin": {"raw": 51_252, "effective": 51_234},
    "z2_1branch_full": {"raw": 51_252, "effective": 25_626},
    "z2_5branch_full": {"raw": 57_608, "effective": 28_804},
    "z2_5branch_layernorm": {"raw": 57_648, "effective": 28_824},
    "z2_5branch_pure_basis": {"raw": 57_608, "effective": 28_804},
    "z2_5branch_marshall": {"raw": 57_608, "effective": 28_804},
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
    return {
        "experiment": RESULT_SET_ID,
        "arm_id": arm_id,
        "model_class": model_class,
        "structural_config": {
            "units": UNITS,
            "branch_count": arm["branch_count"],
            "branch_input_dimension": arm["branch_input_dimension"],
            "branch_output_dimension": arm["branch_output_dimension"],
            "branch_transform": arm["branch_transform"],
            "normalization": arm["normalization"],
            "symmetry_group": (
                None if arm["symmetry_scope"] == "none" else "Z2"
            ),
            "symmetry_scope": arm["symmetry_scope"],
            "initialization": arm["initialization"],
            "phase_convention": arm["phase_convention"],
            "ekan_grid_size": (
                None if arm_id == "original_bspline_1branch" else 3
            ),
            "ekan_spline_order": (
                None if arm_id == "original_bspline_1branch" else 3
            ),
            "ekan_grid_epsilon": (
                None if arm_id == "original_bspline_1branch" else 1.0
            ),
        },
        "lattice_size": LATTICE_SIZE,
        "num_spins": NUM_SPINS,
        "num_bonds": NUM_BONDS,
        "boundary_condition": "periodic",
        "hamiltonian": "square_j1_heisenberg",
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
        "run_policy": "fresh_process_serial_execution_on_visible_gpu_0",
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
        "grid_update_steps": list(GRID_UPDATE_STEPS),
        "grid_update_variant": "fixed_uniform_grid",
        "print_every": PRINT_EVERY,
        "parameter_count": parameter_count,
        "effective_parameter_count": effective_parameter_count,
        "primary_metric": "trailing_10_mean_energy_per_site",
        "paired_unit": "seed",
        "evaluation_performed": False,
        "source_dependencies": source_dependencies,
    }
