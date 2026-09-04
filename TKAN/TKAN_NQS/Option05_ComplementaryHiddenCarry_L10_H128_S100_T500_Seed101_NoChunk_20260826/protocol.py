"""Locked protocol for the complementary output-gate hidden carry."""


LATTICE_SIZE = 10
UNITS = 128
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 10
DIAGNOSTIC_SEED = 20_260_826
DIAGNOSTIC_SAMPLES = 100
NUM_SPINS = LATTICE_SIZE * LATTICE_SIZE
NUM_BONDS = 2 * NUM_SPINS
CONNECTED_CONFIGURATIONS_PER_STEP = TRAIN_SAMPLES * NUM_BONDS
EXPECTED_PARAMETER_COUNT = 60_476
PARENT_PARAMETER_COUNT = 60_475
MOSS_PARAMETER_COUNT = 60_344
EXPERIMENT = (
    "option05_complementary_hidden_carry_l10_h128_s100_t500_"
    "seed101_no_chunk_20260826"
)
PARENT_LAST_10_ENERGY_PER_SITE = -0.649488410949707
FAILED_SHORTCUT_LAST_10_ENERGY_PER_SITE = -0.649423957824707
MOSS_LAST_10_ENERGY_PER_SITE = -0.6533686981201171

FAILED_SHORTCUT_EVIDENCE = {
    "last_10_energy_per_site": FAILED_SHORTCUT_LAST_10_ENERGY_PER_SITE,
    "last_20_energy_per_site": -0.6489563598632813,
    "best_energy_per_site": -0.6532415771484374,
    "best_step": 472,
    "final_gamma": 0.005326387006789446,
    "shortcut_to_main_rms_ratio": 0.0048157647252082825,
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
    "TKAN/TKAN_NQS/Option05_OutputGatedHiddenShortcut_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_output_gated_hidden_shortcut_l10_h128_s100_t500_seed101_no_chunk_20260826/training.csv": "fb6cef6e46e1634a9329072a76b01622694399411278fad001cb0ed814880650",
    "TKAN/TKAN_NQS/Option05_OutputGatedHiddenShortcut_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_output_gated_hidden_shortcut_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json": "846682af3177f1cab20941c34f12d2e1424b5876823fa34f7e80c198cf858e5e",
    "Moss/Square/RNN.py": "e0c9d9948808dca5db7265d387ec1836a01c937ff1bbad76f38fc9bdf51ae65f",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": "9d0ec0574343009f7d5b2b611c3260cebdf102ea903fe7dcfb174fa9aa9c560c",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": "8f132462fab4807f8d89840e9bcc0d6cc229d94492f6575ce7b96a549e9ad169",
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/result.json": "18e977b3a4523ed9437478acb09eb116384d5f23187039c8e6ae32b30a5f7db5",
}


def experiment_protocol(source_dependencies):
    return {
        "experiment": EXPERIMENT,
        "model": "option05_half_bias_complementary_hidden_carry",
        "source_model_modified": False,
        "isolated_change": {
            "location": "final recurrent hidden output only",
            "parent_equation": "hidden = output_gate * tanh(cell_state)",
            "variant_equation": (
                "hidden = output_gate * tanh(cell_state) + "
                "rho * (1 - output_gate) * previous_hidden"
            ),
            "rho_shape": [],
            "rho_initializer": "zeros",
            "trainable_parameters_added": 1,
            "initial_function": "exact half-bias parent because rho is zero",
            "failed_o_gated_control": FAILED_SHORTCUT_EVIDENCE,
            "cross_arm_isolation": (
                "d h/d gamma + d h/d rho = previous_hidden"
            ),
            "literature_boundary": (
                "Moss and highway networks motivate complementary carry, but "
                "the TKAN output gate is not a published update/transform gate"
            ),
            "unchanged": [
                "+0.5 forget-bias and 0.12 probability-head initialization",
                "input forget candidate and KAN output-gate equations",
                "main cell update and signed KAN cell write",
                "all RKAN branch updates and spatial periodic paths",
                "probability phase optimizer Hamiltonian and VMC estimator",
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
        "moss_parameter_count": MOSS_PARAMETER_COUNT,
        "parameter_difference_vs_parent": 1,
        "parameter_difference_vs_moss": 132,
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
        "post_training_diagnostic": {
            "seed": DIAGNOSTIC_SEED,
            "samples": DIAGNOSTIC_SAMPLES,
            "metrics": [
                "main_hidden_rms",
                "complementary_carry_rms",
                "carry_to_main_rms_ratio",
                "output_gate_mean",
            ],
        },
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; row 500 is after 499 updates"
        ),
        "source_dependencies": source_dependencies,
    }
