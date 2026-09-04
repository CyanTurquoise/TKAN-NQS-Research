"""Locked protocol for scalar plus centered-vector KAN cell-write strength."""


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
EXPECTED_PARAMETER_COUNT = 60_603
PARENT_PARAMETER_COUNT = 60_475
FAILED_VECTOR_PARAMETER_COUNT = 60_602
MOSS_PARAMETER_COUNT = 60_344
EXPERIMENT = (
    "option05_scalar_centered_vector_kan_cell_write_l10_h128_s100_t500_"
    "seed101_no_chunk_20260826"
)
PARENT_LAST_10_ENERGY_PER_SITE = -0.649488410949707
FAILED_VECTOR_LAST_10_ENERGY_PER_SITE = -0.6482671279907226
MOSS_LAST_10_ENERGY_PER_SITE = -0.6533686981201171

CHECKPOINT_EVIDENCE = {
    "parent_scalar_beta": 0.10609189420938492,
    "diagnostic_samples": 100,
    "uniform_vector_gradient_sum": 0.38493573665618896,
    "uniform_vector_gradient_mean": 0.0030073104426264763,
    "uniform_vector_gradient_std": 0.03683662414550781,
    "uniform_vector_gradient_min": -0.10728874802589417,
    "uniform_vector_gradient_max": 0.17605985701084137,
    "uniform_vector_gradient_l2": 0.4181453585624695,
    "uniform_vector_gradient_mean_abs": 0.02498440258204937,
    "uniform_vector_gradient_fraction_positive": 0.5,
    "uniform_vector_gradient_fraction_negative": 0.5,
    "failed_vector_last_10_energy_per_site": FAILED_VECTOR_LAST_10_ENERGY_PER_SITE,
    "failed_vector_best_energy_per_site": -0.6548522186279296,
    "failed_vector_best_step": 493,
    "failed_vector_final_beta_mean": 0.0175752155482769,
    "failed_vector_final_beta_std": 0.020785531029105186,
    "failed_vector_final_beta_min": -0.028229497373104095,
    "failed_vector_final_beta_max": 0.07670055329799652,
    "failed_vector_final_beta_l2": 0.3079587519168854,
    "failed_vector_centered_deviation_l2": 0.2351614534854889,
}

EXPECTED_SOURCE_HASHES = {
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py": "62718326d926b8a4d0ac18d10d23f82313e4f7534ba7e8eacbbc1e6479d2c1e8",
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/experimental_tkan.py": "1493c6d06c0fca75d5f54ce052468661591540fb5263b6fe540f048bc2cf949c",
    "TKAN/TKAN_NQS/Option05_ContextAwareKANBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/context_branch_model.py": "8f461d26746e649963faecfe271cd6f1c58f6bb40aff349a905192f90568ae06",
    "TKAN/TKAN_NQS/Option05_KANCellWriteResidual_L10_H128_S100_T500_Seed101_NoChunk_20260825/cell_write_model.py": "f4304d6b06ef203ab1d1574ca27d31ba0dc16e3b8d4124d64ada5c285034ef20",
    "TKAN/TKAN_NQS/Option05_DirectionalVerticalSpinBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/vertical_spin_branch_model.py": "a9aebaa0fcbedb7308de17fa9c2c2ded274f14135541cae949b032be3380f5f8",
    "TKAN/TKAN_NQS/Option05_CausalPeriodicSpinPaths_L10_H128_S100_T500_Seed101_NoChunk_20260826/periodic_spin_models.py": "bfe89e5ff63e71cc4505988b7f131460f7bc268425282181da6ef0566617de69",
    "TKAN/TKAN_NQS/Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826/vertical_wrap_hidden_model.py": "8e7d68a9aedba679b171e99f2f941d6f02fc3fb617e61d55ca51d16342415879",
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/init_models.py": "49a53b97840a3e9de6979f0d8d3dee60e30b8941f3ab9df1bf11104deb10c420",
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/forget_bias_model.py": "001c727c0dce711bc9710d4fd59c4676c7247ff289f15070293575d9ccc3d986",
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/protocol.py": "5e790d2101a5a3b17db5c67192285476625f99d18dade11f3465c98fb98afa3a",
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/training.csv": "d97117eb2ef70872a43e439980862cb86831a04a75bb7e5163607af0bbdde473",
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json": "ddaec04c4b43e5782dbfb56a54f725ded7fd53c5dbee00477885dff531f9a29f",
    "TKAN/TKAN_NQS/Option05_VectorKANCellWriteScale_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_vector_kan_cell_write_scale_l10_h128_s100_t500_seed101_no_chunk_20260826/training.csv": "fb57856bde34ee81a5e69a94d76db0f1b6c006cec86b7ae40da1c6d6225d7356",
    "TKAN/TKAN_NQS/Option05_VectorKANCellWriteScale_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_vector_kan_cell_write_scale_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json": "df2857f0685b28ae121667dff328206271010cd4480f62fa1d51a588946a4fc3",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": "9d0ec0574343009f7d5b2b611c3260cebdf102ea903fe7dcfb174fa9aa9c560c",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": "8f132462fab4807f8d89840e9bcc0d6cc229d94492f6575ce7b96a549e9ad169",
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/result.json": "18e977b3a4523ed9437478acb09eb116384d5f23187039c8e6ae32b30a5f7db5",
    "TKAN/TKAN_NQS/Option05_VectorKANCandidateCoupling_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_vector_kan_candidate_coupling_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json": "7b1478d6fb4a80eb8f2195c1109dc04387030e2338a044726b4857fdd363491b",
    "TKAN/TKAN_NQS/Option05_UpperSpinBranches_NoCellWrite_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_upper_spin_branches_no_cell_write_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json": "ea6da0668bc8d37d9a54753eaa052b5c0e535d37ff16e09ec01be24704d867af",
    "TKAN/TKAN_NQS/Option05_DirectionalVerticalSpinBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_directional_vertical_spin_branches_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json": "44114cbcc21776e8b841a321a618e13274044ddd370fd72154037c48fb9cd264",
}


def experiment_protocol(source_dependencies):
    return {
        "experiment": EXPERIMENT,
        "model": "option05_half_forget_bias_scalar_centered_vector_kan_cell_write",
        "source_model_modified": False,
        "isolated_change": {
            "location": "signed KAN main-cell write strength",
            "equation": (
                "beta_eff = beta_scalar + d - mean(d); "
                "c += beta_eff * input_gate * tanh(kan_logit)"
            ),
            "scalar_beta_shape": [],
            "raw_deviation_shape": [UNITS],
            "effective_beta_shape": [UNITS],
            "scalar_initializer": "zeros",
            "deviation_initializer": "zeros",
            "trainable_parameters_added": UNITS,
            "effective_beta_is_variable": False,
            "initial_function": "exact half-bias parent because scalar and d are zero",
            "expressivity": (
                "same effective H-vector family as the failed free-vector arm; "
                "the coordinates separate its mean from channel deviations"
            ),
            "gradient_decomposition": {
                "scalar": "sum of effective-channel gradients",
                "deviation": "effective-channel gradient minus its mean",
                "deviation_gradient_sum": 0.0,
            },
            "raw_deviation_gauge": (
                "adding a constant to every raw d leaves beta_eff unchanged"
            ),
            "checkpoint_evidence": CHECKPOINT_EVIDENCE,
            "risk_boundary": (
                "the free H-vector beta failed its endpoint and had greater "
                "last-10 row variation; separating a coherent scalar direction "
                "may improve optimization but does not guarantee stability"
            ),
            "paper_transfer_boundary": (
                "TKAN gates and recurrent KAN content are vector-valued and ReZero "
                "supports zero-initialized scalar residual strengths, but no cited "
                "paper tests this scalar-plus-centered-deviation NQS equation"
            ),
            "unchanged": [
                "+0.5 forget-bias initialization",
                "0.12 probability-head initialization",
                "the validated scalar beta variable and its zero initialization",
                "candidate_kan_scale remains scalar and zero initialized",
                "all spatial periodic branch and head equations",
                "optimizer Hamiltonian and full-batch VMC estimator",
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
        "connected_configurations_per_step": CONNECTED_CONFIGURATIONS_PER_STEP,
        "chunking": False,
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "parent_parameter_count": PARENT_PARAMETER_COUNT,
        "failed_vector_parameter_count": FAILED_VECTOR_PARAMETER_COUNT,
        "moss_parameter_count": MOSS_PARAMETER_COUNT,
        "parameter_difference_vs_parent": EXPECTED_PARAMETER_COUNT - PARENT_PARAMETER_COUNT,
        "parameter_difference_vs_failed_vector": EXPECTED_PARAMETER_COUNT - FAILED_VECTOR_PARAMETER_COUNT,
        "parameter_difference_vs_moss": EXPECTED_PARAMETER_COUNT - MOSS_PARAMETER_COUNT,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "global_spin_flip_z2": False,
        "evaluation_performed": False,
        "primary_metric": "last_10_mean_energy_per_site",
        "advance_gate": {
            "beat_half_forget_bias_parent": PARENT_LAST_10_ENERGY_PER_SITE,
            "complete_stage1_beat_moss": MOSS_LAST_10_ENERGY_PER_SITE,
            "direction": "lower_is_better",
        },
        "descriptive_control": {
            "failed_free_vector_last_10_energy_per_site": FAILED_VECTOR_LAST_10_ENERGY_PER_SITE,
        },
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; row 500 is after 499 updates"
        ),
        "source_dependencies": source_dependencies,
    }
