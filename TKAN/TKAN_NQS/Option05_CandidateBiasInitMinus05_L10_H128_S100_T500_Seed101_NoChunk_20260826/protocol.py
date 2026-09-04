"""Locked protocol for candidate-bias initialization at -0.5."""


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
EXPECTED_PARAMETER_COUNT = 60_475
INPUT_BIAS_INITIAL_VALUE = 0.0
FORGET_BIAS_INITIAL_VALUE = 0.5
PARENT_CANDIDATE_BIAS_INITIAL_VALUE = 0.0
CANDIDATE_BIAS_INITIAL_VALUE = -0.5
EXPERIMENT = (
    "option05_candidate_bias_init_minus_05_l10_h128_s100_t500_"
    "seed101_no_chunk_20260826"
)

FORGET_BIAS_PARENT_LAST_10_ENERGY_PER_SITE = -0.649488410949707
MOSS_LAST_10_ENERGY_PER_SITE = -0.6533686981201171

EXPECTED_SOURCE_HASHES = {
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/init_models.py": (
        "49a53b97840a3e9de6979f0d8d3dee60e30b8941f3ab9df1bf11104deb10c420"
    ),
    "TKAN/TKAN_NQS/Option05_KANCellWriteResidual_L10_H128_S100_T500_Seed101_NoChunk_20260825/cell_write_model.py": (
        "f4304d6b06ef203ab1d1574ca27d31ba0dc16e3b8d4124d64ada5c285034ef20"
    ),
    "TKAN/TKAN_NQS/Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826/vertical_wrap_hidden_model.py": (
        "8e7d68a9aedba679b171e99f2f941d6f02fc3fb617e61d55ca51d16342415879"
    ),
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/forget_bias_model.py": (
        "001c727c0dce711bc9710d4fd59c4676c7247ff289f15070293575d9ccc3d986"
    ),
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/protocol.py": (
        "5e790d2101a5a3b17db5c67192285476625f99d18dade11f3465c98fb98afa3a"
    ),
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": (
        "9d0ec0574343009f7d5b2b611c3260cebdf102ea903fe7dcfb174fa9aa9c560c"
    ),
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": (
        "8f132462fab4807f8d89840e9bcc0d6cc229d94492f6575ce7b96a549e9ad169"
    ),
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/training.csv": (
        "d97117eb2ef70872a43e439980862cb86831a04a75bb7e5163607af0bbdde473"
    ),
    "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json": (
        "ddaec04c4b43e5782dbfb56a54f725ded7fd53c5dbee00477885dff531f9a29f"
    ),
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/result.json": (
        "18e977b3a4523ed9437478acb09eb116384d5f23187039c8e6ae32b30a5f7db5"
    ),
}


def experiment_protocol(source_dependencies):
    return {
        "experiment": EXPERIMENT,
        "model": "option05_half_forget_bias_candidate_bias_minus_05",
        "source_model_modified": False,
        "isolated_change": {
            "location": "initial packed main candidate-bias block",
            "bias_slice": [2 * UNITS, 3 * UNITS],
            "parent_initial_value": PARENT_CANDIDATE_BIAS_INITIAL_VALUE,
            "variant_initial_value": CANDIDATE_BIAS_INITIAL_VALUE,
            "trainable_parameters_added": 0,
            "equations_changed": False,
            "unchanged": [
                "input-bias block remains zero",
                "forget-bias block remains 0.5",
                "sigmoid candidate activation",
                "candidate_kan_scale and kan_cell_write_scale remain zero-start trainable scalars",
                "all other initialized tensor values and model equations",
                "0.12x probability head and phase head",
                "Hamiltonian optimizer and VMC estimator",
            ],
            "evidence_boundary": (
                "generic activation literature identifies nonzero-mean sigmoid "
                "drift, but no primary TKAN or NQS study prescribes a negative "
                "candidate bias; -0.5 is a conservative code-diagnostic probe"
            ),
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
        "moss_parameter_count": 60_344,
        "parameter_difference_vs_moss": 131,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "global_spin_flip_z2": False,
        "evaluation_performed": False,
        "primary_metric": "last_10_mean_energy_per_site",
        "advance_gate": {
            "beat_forget_bias_parent": FORGET_BIAS_PARENT_LAST_10_ENERGY_PER_SITE,
            "complete_stage1_beat_moss": MOSS_LAST_10_ENERGY_PER_SITE,
            "direction": "lower_is_better",
        },
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; "
            "row 500 is after 499 updates"
        ),
        "source_dependencies": source_dependencies,
    }
