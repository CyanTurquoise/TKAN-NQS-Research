"""Locked direction-specific upper-spin main-gate protocol."""

LATTICE_SIZE = 10
UNITS = 128
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 10
NUM_SPINS = 100
NUM_BONDS = 200
CONNECTED_CONFIGURATIONS_PER_STEP = 20_000
EXPECTED_PARAMETER_COUNT = 61_198
EXPERIMENT = "option05_directional_vertical_spin_main_gates_l10_h128_s100_t500_seed101_no_chunk_20260826"

PREVIOUS_WINNER_LAST_10_ENERGY_PER_SITE = -0.6378002243041992
MOSS_LAST_10_ENERGY_PER_SITE = -0.6533686981201171

EXPECTED_SOURCE_HASHES = {
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py": "62718326d926b8a4d0ac18d10d23f82313e4f7534ba7e8eacbbc1e6479d2c1e8",
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/experimental_tkan.py": "1493c6d06c0fca75d5f54ce052468661591540fb5263b6fe540f048bc2cf949c",
    "TKAN/TKAN_NQS/Option05_ContextAwareKANBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/context_branch_model.py": "8f461d26746e649963faecfe271cd6f1c58f6bb40aff349a905192f90568ae06",
    "TKAN/TKAN_NQS/Option05_KANCandidateCoupling_L10_H128_S100_T500_Seed101_NoChunk_20260825/kan_candidate_model.py": "9bc086ca42b051b309b55abcbbc2963457e7e59a3df228d795f808ad52b895e6",
    "TKAN/TKAN_NQS/Option05_KANCellWriteResidual_L10_H128_S100_T500_Seed101_NoChunk_20260825/cell_write_model.py": "f4304d6b06ef203ab1d1574ca27d31ba0dc16e3b8d4124d64ada5c285034ef20",
    "TKAN/TKAN_NQS/Option05_DirectionalVerticalSpinBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/vertical_spin_branch_model.py": "a9aebaa0fcbedb7308de17fa9c2c2ded274f14135541cae949b032be3380f5f8",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": "9d0ec0574343009f7d5b2b611c3260cebdf102ea903fe7dcfb174fa9aa9c560c",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": "8f132462fab4807f8d89840e9bcc0d6cc229d94492f6575ce7b96a549e9ad169",
    "TKAN/TKAN_NQS/Option05_DirectionalVerticalSpinBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_directional_vertical_spin_branches_l10_h128_s100_t500_seed101_no_chunk_20260825/training.csv": "72735fa82dada40830813a557d6fc7cda911882bdccde072337ef3aa436c4a3f",
    "TKAN/TKAN_NQS/Option05_DirectionalVerticalSpinBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_directional_vertical_spin_branches_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json": "44114cbcc21776e8b841a321a618e13274044ddd370fd72154037c48fb9cd264",
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/training.csv": "ff618237868a66a3ed8722ad74edd7854a8f52f8dae0352dc7d0f6a4f4644275",
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/result.json": "18e977b3a4523ed9437478acb09eb116384d5f23187039c8e6ae32b30a5f7db5",
}


def experiment_protocol(source_dependencies):
    return {
        "experiment": EXPERIMENT,
        "model": "option05_upper_spin_branch_and_main_gate_maps",
        "source_model_modified": False,
        "isolated_change": {
            "location": "main input, forget, and candidate logits",
            "baseline": "previous-spin and mixed-hidden affine logits",
            "variant": "baseline plus a separate zero-initialized map of the causal upper spin",
            "added_kernel_shape": [2, 3 * UNITS],
            "trainable_parameters_added": 6 * UNITS,
            "initial_function": "exact previous winner because the new kernel is zero",
            "reason_from_previous_result": (
                "a separate 40-parameter upper-spin KAN-branch map improved last10 from -0.60710792 to -0.63780022"
            ),
            "unchanged": [
                "upper-spin branch maps and causal traversal",
                "vertical hidden path",
                "scalar KAN candidate and signed cell-write routes",
                "branch states/functions and probability/phase heads",
            ],
        },
        "lattice_size": 10,
        "num_spins": 100,
        "num_bonds": 200,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg",
        "j1": 1.0,
        "j2": 0.0,
        "units": 128,
        "samples_per_step": 100,
        "steps": 500,
        "learning_rate": 5e-4,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": [-10.0, 10.0],
        "seed": 101,
        "local_energy_batching": "all_samples_all_bonds",
        "connected_configurations_per_step": 20_000,
        "chunking": False,
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "moss_parameter_count": 60_344,
        "parameter_difference_vs_moss": 854,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "global_spin_flip_z2": False,
        "evaluation_performed": False,
        "primary_metric": "last_10_mean_energy_per_site",
        "advance_gate": {
            "beat_previous_winner": PREVIOUS_WINNER_LAST_10_ENERGY_PER_SITE,
            "complete_stage1_beat_moss": MOSS_LAST_10_ENERGY_PER_SITE,
            "direction": "lower_is_better",
        },
        "energy_row_semantics": "row k is sampled before optimizer update k; row 500 is after 499 updates",
        "source_dependencies": source_dependencies,
    }
