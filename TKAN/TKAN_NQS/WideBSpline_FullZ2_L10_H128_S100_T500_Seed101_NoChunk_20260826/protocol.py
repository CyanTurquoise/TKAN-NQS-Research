"""Locked protocol for the full-Z2 wide B-spline TKAN-NQS."""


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
EXPECTED_RAW_PARAMETER_COUNT = 57_388
EXPECTED_EFFECTIVE_PARAMETER_COUNT = 28_694
PARENT_RAW_PARAMETER_COUNT = 57_388
PARENT_LAST_10_ENERGY_PER_SITE = -0.49932738113403313
RESULT_SET_ID = (
    "wide_bspline_full_z2_l10_h128_s100_t500_seed101_no_chunk_20260826"
)


EXPECTED_SOURCE_HASHES = {
    "TKAN/Env/TKANQS/lib/python3.12/site-packages/keras_efficient_kan/kan.py": (
        "af8a42bc137441184b367b783609a3fd065d101fe6f191f5a3e73ad00a42f69e"
    ),
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/experimental_tkan.py": (
        "1493c6d06c0fca75d5f54ce052468661591540fb5263b6fe540f048bc2cf949c"
    ),
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py": (
        "62718326d926b8a4d0ac18d10d23f82313e4f7534ba7e8eacbbc1e6479d2c1e8"
    ),
    "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/protocol.py": (
        "c984ae1ff0b808a0eb41ca220f2928fc19a2ae5d3fb942d282e9d02c53632418"
    ),
    "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825/wide_bspline/training.csv": (
        "9a000e879e35ce799b69b2722e66bfc55df09d8287725f6f5961c26a994b4f53"
    ),
    "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825/wide_bspline/result.json": (
        "c80d5a1cc894ee5d9b13f27c2d0964f4a4570a4f4cfc71150d5b37a1bcac61b2"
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
        "model": "wide_bspline_full_global_spin_flip_z2",
        "model_option_id": "option_02_wide_spline",
        "derived_copy_on_write": True,
        "parent_source_modified": False,
        "structural_config": {
            "units": UNITS,
            "branch_count": 5,
            "branch_input_dimension": 4,
            "branch_output_dimension": 8,
            "branch_transform": "pair_equivariant_kanlinear",
            "spline_grid_size": 3,
            "spline_orders": [0, 1, 2, 3, 4],
            "normalization": "trainable_pair_tied_layernorm",
            "base_activation": "relu",
            "branch_output": "projected_base_path_plus_projected_spline_path",
            "independent_projection_initializers": False,
            "scan": "unchanged_one_dimensional_snake",
            "probability_head": "z2_projected_dense",
            "phase_head": "z2_projected_dense",
            "forget_bias_initial_value": 1.0,
            "grid_policy": "fixed_pair_tied_uniform_grid",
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
                "LayerNorm gamma and beta plus fixed pair-tied grid rows",
                "KANLinear ReLU base kernels and biases",
                "every basis-slot A-to-D spline kernel",
                "main input and recurrent gate kernels and gate bias",
                "branch input and state kernels",
                "branch output and state coefficients",
                "branch aggregation kernel and bias",
                "probability and phase heads",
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
            "The exact Z2 constraint reduces effective degrees of freedom from "
            "57,388 to 28,694; this is structure-matched but not "
            "effective-capacity-matched."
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
