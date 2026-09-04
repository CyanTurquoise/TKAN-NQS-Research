"""Locked protocol for the unconstrained five-branch LayerNorm EKAN control."""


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
ARM_ID = "layernorm_ekan_unconstrained"
RESULT_SET_ID = (
    "layernorm_ekan_unconstrained_l10_h128_s100_t500_"
    "seed101_no_chunk_20260826"
)
EXPECTED_RAW_PARAMETER_COUNT = 57_648
EXPECTED_EFFECTIVE_PARAMETER_COUNT = 57_648
CONSTRAINED_PARENT_RAW_PARAMETER_COUNT = 57_648
CONSTRAINED_PARENT_EFFECTIVE_PARAMETER_COUNT = 28_824


EXPECTED_SOURCE_HASHES = {
    "TKAN/TKAN_NQS/LayerNormEKAN_Unconstrained_L10_H128_S100_T500_Seed101_NoChunk_20260826/unconstrained_model.py": (
        "__MODEL_SHA256__"
    ),
    "TKAN/TKAN_NQS/Z2EKAN_Ablations_L10_H128_S100_T500_Seeds101_103_20260825/ablation_model.py": (
        "60405ebb8acf234642edf028089c0a0d1c5021f4d97406ea4f94116e41cb3367"
    ),
    "TKAN/TKAN_NQS/EKAN_Z2_Option05_NoChunk_L10_H128_S100_T200_Seeds101_103_20260824/ekan_tf.py": (
        "f8ef1fa4a338a88becd629be011f9797d40eb5ef8c4ec4677bb0f5b12264c744"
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
        "arm_id": ARM_ID,
        "model_class": "LayerNormEKANUnconstrainedNQS",
        "derived_copy_on_write": True,
        "parent_source_modified": False,
        "isolated_factor": (
            "remove all internal global-spin-flip Z2 Reynolds projections and "
            "LayerNorm pair tying"
        ),
        "preserved_raw_initialization": True,
        "structural_config": {
            "units": UNITS,
            "branch_count": 5,
            "branch_input_dimension": 4,
            "branch_output_dimension": 8,
            "branch_transform": "unconstrained_ekan_gated_bspline_plus_silu",
            "normalization": "ordinary_untied_layernorm",
            "layernorm_epsilon": 1e-3,
            "ekan_grid_size": 3,
            "ekan_spline_order": 3,
            "ekan_basis_count": 7,
            "ekan_grid_epsilon": 1.0,
            "grid_policy": "fixed_uniform_grid_no_adaptive_update",
            "causal_traversal": "same_square_lattice_snake_scan_as_parent",
            "phase_convention": "learned_unconstrained_softsign_times_pi_head",
            "main_candidate_activation": "sigmoid",
        },
        "symmetry": {
            "internal_group": "none",
            "internal_global_spin_flip_z2": False,
            "site_permutation": False,
            "reynolds_projection": False,
            "layernorm_pair_tying": False,
            "orbit_averaging": False,
            "generic_fixed_site_flip_invariance_expected": False,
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
        "constrained_parent_raw_parameter_count": (
            CONSTRAINED_PARENT_RAW_PARAMETER_COUNT
        ),
        "constrained_parent_effective_parameter_count": (
            CONSTRAINED_PARENT_EFFECTIVE_PARAMETER_COUNT
        ),
        "use_complex": True,
        "internal_global_spin_flip_z2": False,
        "global_spin_flip_z2": False,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spatial_parity": False,
        "legacy_spin_parity": False,
        "spin_parity_orbit_averaging": False,
        "evaluation_performed": False,
        "primary_metric": "last_10_mean_energy_per_site",
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; row 500 is after 499 updates"
        ),
        "failure_policy": "no_retry_no_resume_no_repair_no_fallback",
        "source_dependencies": source_dependencies,
    }
