"""Locked protocol for fixed probability-logit scale 0.95."""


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
PROBABILITY_LOGIT_SCALE = 0.95
SOFTMAX_TEMPERATURE = 1.0 / PROBABILITY_LOGIT_SCALE
PROBABILITY_KERNEL_INITIAL_SCALE = 0.12
FORGET_BIAS_INITIAL_VALUE = 0.5
EXPECTED_PARAMETER_COUNT = 60_475
PARENT_PARAMETER_COUNT = 60_475
MOSS_PARAMETER_COUNT = 60_344
EXPERIMENT = (
    "option05_forget_bias_half_probability_logit_scale_095_"
    "l10_h128_s100_t500_seed101_no_chunk_20260826"
)
PARENT_LAST_10_ENERGY_PER_SITE = -0.649488410949707
MOSS_LAST_10_ENERGY_PER_SITE = -0.6533686981201171

FROZEN_CALIBRATION = {
    "method": (
        "checkpoint iteration 500; TensorFlow seed 20260825; 100 self-sampled "
        "configurations; 200 bonds; full 20000 connected configurations"
    ),
    "parent": {
        "logit_scale": 1.0,
        "energy_per_site": -0.6478632092475891,
        "diagonal_per_site": -0.1467999964952469,
        "offdiagonal_real_per_site": -0.5010632872581482,
        "opposite_bond_fraction": 0.6467999815940857,
        "mean_ratio_magnitude_opposite": 0.777042031288147,
        "rms_circular_error_to_pi_radians": 0.07672549039125443,
    },
    "scaled": {
        "logit_scale": PROBABILITY_LOGIT_SCALE,
        "energy_per_site": -0.647337019443512,
        "diagonal_per_site": -0.14079999923706055,
        "offdiagonal_real_per_site": -0.5065370202064514,
        "opposite_bond_fraction": 0.6407999992370605,
        "mean_ratio_magnitude_opposite": 0.7928724884986877,
        "rms_circular_error_to_pi_radians": 0.07704667001962662,
    },
    "moss_ratio_reference": 0.7882153391838074,
}

EXPECTED_SOURCE_HASHES = {
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/init_models.py": (
        "49a53b97840a3e9de6979f0d8d3dee60e30b8941f3ab9df1bf11104deb10c420"
    ),
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/protocol.py": (
        "f083c7cbc190d3bad48a185f11f5a1255316d7e2b5924aacf7cca5be89053d0a"
    ),
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/forget_bias_model.py": (
        "001c727c0dce711bc9710d4fd59c4676c7247ff289f15070293575d9ccc3d986"
    ),
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/protocol.py": (
        "5e790d2101a5a3b17db5c67192285476625f99d18dade11f3465c98fb98afa3a"
    ),
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/run_experiment.py": (
        "916561d3575b44b6122f4e64613d1a72828d35177205fc17c2c0a30bd60c0796"
    ),
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/training.csv": (
        "d97117eb2ef70872a43e439980862cb86831a04a75bb7e5163607af0bbdde473"
    ),
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json": (
        "ddaec04c4b43e5782dbfb56a54f725ded7fd53c5dbee00477885dff531f9a29f"
    ),
    "TKAN/TKAN_NQS/Option05_KANCellWriteResidual_L10_H128_S100_T500_Seed101_NoChunk_20260825/cell_write_model.py": (
        "f4304d6b06ef203ab1d1574ca27d31ba0dc16e3b8d4124d64ada5c285034ef20"
    ),
    "TKAN/TKAN_NQS/Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826/vertical_wrap_hidden_model.py": (
        "8e7d68a9aedba679b171e99f2f941d6f02fc3fb617e61d55ca51d16342415879"
    ),
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": (
        "9d0ec0574343009f7d5b2b611c3260cebdf102ea903fe7dcfb174fa9aa9c560c"
    ),
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": (
        "8f132462fab4807f8d89840e9bcc0d6cc229d94492f6575ce7b96a549e9ad169"
    ),
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_probability_head_init_fine_l10_h128_s100_t500_seed101_no_chunk_20260826/twelve_hundredths_probability_head/result.json": (
        "cafdba15739d130ecf2d78519ca69343a1c3ccf5ae90b3018a203e15f17b3d07"
    ),
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/result.json": (
        "18e977b3a4523ed9437478acb09eb116384d5f23187039c8e6ae32b30a5f7db5"
    ),
    "TKAN/TKAN_NQS/Stage1_BareTKAN_Diagnosis_20260826/checkpoint_diagnostics.csv": (
        "3ad60481fcbee3c5355772944662cb8ee5025945453d737cd9c8321f08cdb592"
    ),
}


def experiment_protocol(source_dependencies):
    return {
        "experiment": EXPERIMENT,
        "model": "option05_half_forget_bias_probability_logit_scale_095",
        "source_model_modified": False,
        "isolated_change": {
            "location": "conditional probability logits only",
            "equation": "logits_scaled = 0.95 * Dense_probability(hidden)",
            "baseline_logit_scale": 1.0,
            "variant_logit_scale": PROBABILITY_LOGIT_SCALE,
            "softmax_temperature": SOFTMAX_TEMPERATURE,
            "trainable_parameters_added": 0,
            "fixed_scale": True,
            "probability_kernel_initial_scale": PROBABILITY_KERNEL_INITIAL_SCALE,
            "forget_bias_initial_value": FORGET_BIAS_INITIAL_VALUE,
            "frozen_checkpoint_calibration": FROZEN_CALIBRATION,
            "evidence_boundary": (
                "the frozen calibration proves that 0.95 raises connected-state "
                "ratio magnitude and restores off-diagonal energy at fixed weights; "
                "it does not prove a fresh VMC run will lower total energy because "
                "the self-sampled opposite-bond fraction and diagonal term changed"
            ),
            "literature_boundary": (
                "autoregressive-NQS work shows that broad outputs combined with "
                "softmax localize amplitudes, but does not prescribe fixed 0.95 "
                "temperature scaling for TKAN or this Hamiltonian"
            ),
            "unchanged": [
                "+0.5 forget-bias initialization",
                "0.12 probability-head kernel initialization",
                "all trainable variables and parameter count",
                "all recurrent spatial and KAN equations",
                "phase-head input and equation",
                "autoregressive traversal and conditional softmax normalization",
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
        "moss_parameter_count": MOSS_PARAMETER_COUNT,
        "parameter_difference_vs_parent": 0,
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
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; row 500 is after 499 updates"
        ),
        "source_dependencies": source_dependencies,
    }
