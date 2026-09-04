"""Locked protocol for scalar KAN-to-candidate coupling on the current winner."""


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
EXPECTED_PARAMETER_COUNT = 60_389
EXPERIMENT = "option05_kan_candidate_coupling_l10_h128_s100_t500_seed101_no_chunk_20260825"

PARENT_LAST_10_ENERGY_PER_SITE = -0.5744965286254883
PREVIOUS_WINNER_LAST_10_ENERGY_PER_SITE = -0.5942239990234375
MOSS_LAST_10_ENERGY_PER_SITE = -0.6533686981201171

EXPECTED_SOURCE_HASHES = {
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py": "62718326d926b8a4d0ac18d10d23f82313e4f7534ba7e8eacbbc1e6479d2c1e8",
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/experimental_tkan.py": "1493c6d06c0fca75d5f54ce052468661591540fb5263b6fe540f048bc2cf949c",
    "TKAN/TKAN_NQS/Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825/vertical_hidden_model.py": "ea645d678b1ab33819a7208eeb06e6c01207f3a1855f4551888030c26935b4ab",
    "TKAN/TKAN_NQS/Option05_ContextAwareKANBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/context_branch_model.py": "8f461d26746e649963faecfe271cd6f1c58f6bb40aff349a905192f90568ae06",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": "9d0ec0574343009f7d5b2b611c3260cebdf102ea903fe7dcfb174fa9aa9c560c",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": "8f132462fab4807f8d89840e9bcc0d6cc229d94492f6575ce7b96a549e9ad169",
    "TKAN/TKAN_NQS/Option05_ContextAwareKANBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_context_aware_kan_branches_l10_h128_s100_t500_seed101_no_chunk_20260825/training.csv": "c9ece83570e7b9693b8a843c06c1f13a3702ec32266c1ed690d42e940b2ea2af",
    "TKAN/TKAN_NQS/Option05_ContextAwareKANBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_context_aware_kan_branches_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json": "20e1c4acb7150548e0f491bcaa523a0f22707bddc1bc4e24d552da6421bafcd4",
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/training.csv": "ff618237868a66a3ed8722ad74edd7854a8f52f8dae0352dc7d0f6a4f4644275",
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/result.json": "18e977b3a4523ed9437478acb09eb116384d5f23187039c8e6ae32b30a5f7db5",
}


def experiment_protocol(source_dependencies):
    return {
        "experiment": EXPERIMENT,
        "model": "option05_context_aware_branches_scalar_kan_candidate_coupling",
        "source_model_modified": False,
        "isolated_change": {
            "location": "main candidate preactivation",
            "baseline": "candidate = sigmoid(main_candidate_logit)",
            "variant": "candidate = sigmoid(main_candidate_logit + alpha * kan_aggregate_logit)",
            "alpha_shape": [],
            "alpha_initial_value": 0.0,
            "trainable_parameters_added": 1,
            "initial_function": "exact context-aware-branch winner because alpha is zero",
            "paper_transfer_boundary": (
                "original TKAN routes the KAN aggregate only to the output gate; candidate coupling is a new NQS hypothesis, not an upstream correction"
            ),
            "unchanged": [
                "fixed vertical traversal and branch hidden-context projections",
                "input and forget gates",
                "five SineKAN functions and branch state updates",
                "KAN output gate",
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
        "connected_configurations_per_step": CONNECTED_CONFIGURATIONS_PER_STEP,
        "chunking": False,
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "moss_parameter_count": 60_344,
        "parameter_difference_vs_moss": 45,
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
