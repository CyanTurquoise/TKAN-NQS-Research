"""Locked protocol for the full-Z2 counterpart of the half-bias winner."""


LATTICE_SIZE = 10
UNITS = 128
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 10
NUM_SPINS = LATTICE_SIZE * LATTICE_SIZE
NUM_BONDS = 2 * NUM_SPINS
CONNECTED_CONFIGURATIONS_PER_STEP = TRAIN_SAMPLES * NUM_BONDS
PROBABILITY_KERNEL_SCALE = 0.12
FORGET_BIAS_INITIAL_VALUE = 0.5
EXPECTED_RAW_PARAMETER_COUNT = 60_475
EXPECTED_EFFECTIVE_PARAMETER_COUNT = 30_241
PARENT_RAW_PARAMETER_COUNT = 60_475
PARENT_LAST_10_ENERGY_PER_SITE = -0.649488410949707
RESULT_SET_ID = (
    "half_bias_winner_full_z2_l10_h128_s100_t500_"
    "seed101_no_chunk_20260826"
)


EXPECTED_SOURCE_HASHES = {
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/forget_bias_model.py": (
        "001c727c0dce711bc9710d4fd59c4676c7247ff289f15070293575d9ccc3d986"
    ),
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/protocol.py": (
        "5e790d2101a5a3b17db5c67192285476625f99d18dade11f3465c98fb98afa3a"
    ),
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/training.csv": (
        "d97117eb2ef70872a43e439980862cb86831a04a75bb7e5163607af0bbdde473"
    ),
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json": (
        "ddaec04c4b43e5782dbfb56a54f725ded7fd53c5dbee00477885dff531f9a29f"
    ),
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/experimental_tkan.py": (
        "1493c6d06c0fca75d5f54ce052468661591540fb5263b6fe540f048bc2cf949c"
    ),
    "TKAN/TKAN_NQS/Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826/vertical_wrap_hidden_model.py": (
        "8e7d68a9aedba679b171e99f2f941d6f02fc3fb617e61d55ca51d16342415879"
    ),
    "TKAN/TKAN_NQS/EKAN_Z2_Option05_NoChunk_L10_H128_S100_T200_Seeds101_103_20260824/z2_ekan.py": (
        "50408b2b64d9dfe7bc4642a03b47ec1adcf017760db4783c2e7615b28e40d4a5"
    ),
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": (
        "9d0ec0574343009f7d5b2b611c3260cebdf102ea903fe7dcfb174fa9aa9c560c"
    ),
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": (
        "8f132462fab4807f8d89840e9bcc0d6cc229d94492f6575ce7b96a549e9ad169"
    ),
}


def experiment_protocol(source_dependencies):
    return {
        "experiment": RESULT_SET_ID,
        "model": "half_bias_winner_full_global_spin_flip_z2",
        "derived_copy_on_write": True,
        "parent_source_modified": False,
        "structural_config": {
            "units": UNITS,
            "branch_count": 5,
            "branch_input_dimension": 4,
            "branch_output_dimension": 8,
            "branch_transform": "pair_equivariant_shallow_sinekan_g8",
            "sine_grid_size": 8,
            "causal_traversal": "retained_snake_plus_vertical_frontiers",
            "row_turn_spin_reset": True,
            "vertical_periodic_spin_path": True,
            "vertical_periodic_hidden_path": True,
            "hidden_context_branch_maps": True,
            "kan_candidate_coupling": "invariant_trainable_scalar",
            "kan_cell_write": "invariant_trainable_scalar",
            "wrap_hidden_scales": "five_invariant_trainable_scalars",
            "probability_kernel_initial_scale": PROBABILITY_KERNEL_SCALE,
            "forget_bias_initial_value": FORGET_BIAS_INITIAL_VALUE,
            "grid_policy": "fixed_sine_grid_no_adaptive_update",
        },
        "symmetry": {
            "group": "Z2",
            "nonidentity_configuration_action": "s_i -> 1 - s_i at every fixed site",
            "site_permutation": False,
            "feature_representation": "adjacent_pair_regular_representation",
            "scope": "full_model",
            "character": 1,
            "enforcement": "forward_time_Reynolds_projection",
            "projected_maps": [
                "SineKAN frequency rows amplitude kernels and biases",
                "main input recurrent kernels and gate bias",
                "branch input state and hidden-context kernels",
                "upper-spin and periodic-boundary-spin kernels",
                "branch output and state coefficients",
                "branch aggregation kernel and bias",
                "probability and phase heads",
            ],
            "invariant_scalars": [
                "candidate_kan_scale",
                "kan_cell_write_scale",
                "five branch_vertical_wrap_hidden_scale entries",
            ],
        },
        "lattice_size": LATTICE_SIZE,
        "num_spins": NUM_SPINS,
        "num_bonds": NUM_BONDS,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg",
        "j1": 1.0,
        "j2": 0.0,
        "units": UNITS,
        "samples_per_step": TRAIN_SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": [-10.0, 10.0],
        "seed": SEED,
        "local_energy_batching": "all_samples_all_bonds",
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
        "chunking": False,
        "grid_update_steps": [],
        "raw_parameter_count": EXPECTED_RAW_PARAMETER_COUNT,
        "effective_parameter_count": EXPECTED_EFFECTIVE_PARAMETER_COUNT,
        "parent_raw_parameter_count": PARENT_RAW_PARAMETER_COUNT,
        "use_complex": True,
        "internal_global_spin_flip_z2": True,
        "global_spin_flip_z2": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spatial_parity": False,
        "legacy_spin_parity": False,
        "spin_parity_orbit_averaging": False,
        "evaluation_performed": False,
        "primary_metric": "last_10_mean_energy_per_site",
        "paired_interpretation": (
            "This arm changes the half-bias parent's hypothesis class through "
            "exact internal Z2 constraints and halves many effective degrees of "
            "freedom; it is not a capacity-matched performance attribution."
        ),
        "parent_reference_last_10_energy_per_site": (
            PARENT_LAST_10_ENERGY_PER_SITE
        ),
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; row 500 is after 499 updates"
        ),
        "failure_policy": "no_retry_no_resume_no_repair_no_fallback",
        "source_dependencies": source_dependencies,
    }
