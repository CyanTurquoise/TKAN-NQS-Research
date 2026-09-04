"""Locked protocol for the five-branch LayerNorm Z2-EKAN TKAN-NQS."""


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
ARM_ID = "z2_5branch_layernorm"
EXPERIMENT = "layernorm_ekan_l10_h128_s100_t500_seed101_no_chunk_20260825"
EXPECTED_RAW_PARAMETER_COUNT = 57_648
EXPECTED_EFFECTIVE_PARAMETER_COUNT = 28_824

EXPECTED_SOURCE_HASHES = {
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
        "experiment": EXPERIMENT,
        "arm_id": ARM_ID,
        "model_class": "AblationZ2TKANNQS",
        "source_model_modified": False,
        "structural_config": {
            "units": UNITS,
            "branch_count": 5,
            "branch_input_dimension": 4,
            "branch_output_dimension": 8,
            "branch_transform": "z2_ekan_gated_bspline_plus_silu",
            "normalization": "trainable_z2_pair_tied_layernorm",
            "symmetry_group": "global_spin_flip_Z2",
            "symmetry_scope": "full_model",
            "ekan_grid_size": 3,
            "ekan_spline_order": 3,
            "ekan_grid_epsilon": 1.0,
            "grid_update_steps": [],
            "phase_convention": "learned_z2_projected_phase_head",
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
        "connected_configurations_per_step": CONNECTED_CONFIGURATIONS_PER_STEP,
        "raw_parameter_count": EXPECTED_RAW_PARAMETER_COUNT,
        "effective_parameter_count": EXPECTED_EFFECTIVE_PARAMETER_COUNT,
        "use_complex": True,
        "apply_marshall_sign": False,
        "global_spin_flip_z2": True,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity_orbit_averaging": False,
        "evaluation_performed": False,
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; row 500 is after 499 updates"
        ),
        "source_dependencies": source_dependencies,
    }
