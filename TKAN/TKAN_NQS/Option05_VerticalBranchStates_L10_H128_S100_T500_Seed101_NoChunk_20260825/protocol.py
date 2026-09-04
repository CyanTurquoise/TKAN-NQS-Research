"""Locked vertical RKAN-branch-state protocol on the scalar winner."""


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
EXPERIMENT = "option05_vertical_branch_states_l10_h128_s100_t500_seed101_no_chunk_20260825"

SCALAR_WINNER_LAST_10_ENERGY_PER_SITE = -0.6064274368286133
MOSS_LAST_10_ENERGY_PER_SITE = -0.6533686981201171

EXPECTED_SOURCE_HASHES = {
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py": "62718326d926b8a4d0ac18d10d23f82313e4f7534ba7e8eacbbc1e6479d2c1e8",
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/experimental_tkan.py": "1493c6d06c0fca75d5f54ce052468661591540fb5263b6fe540f048bc2cf949c",
    "TKAN/TKAN_NQS/Option05_ContextAwareKANBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825/context_branch_model.py": "8f461d26746e649963faecfe271cd6f1c58f6bb40aff349a905192f90568ae06",
    "TKAN/TKAN_NQS/Option05_KANCandidateCoupling_L10_H128_S100_T500_Seed101_NoChunk_20260825/kan_candidate_model.py": "9bc086ca42b051b309b55abcbbc2963457e7e59a3df228d795f808ad52b895e6",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": "9d0ec0574343009f7d5b2b611c3260cebdf102ea903fe7dcfb174fa9aa9c560c",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": "8f132462fab4807f8d89840e9bcc0d6cc229d94492f6575ce7b96a549e9ad169",
    "TKAN/TKAN_NQS/Option05_KANCandidateCoupling_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_kan_candidate_coupling_l10_h128_s100_t500_seed101_no_chunk_20260825/training.csv": "782279baec5454b8857260d224cbb5df7581e9a934f8c96f52eccd4d31c998fd",
    "TKAN/TKAN_NQS/Option05_KANCandidateCoupling_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_kan_candidate_coupling_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json": "6785eb4fdb1d1d783f2cfd58cdede2e2b5b598b704f68da1b0614668e134d4e2",
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/training.csv": "ff618237868a66a3ed8722ad74edd7854a8f52f8dae0352dc7d0f6a4f4644275",
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/result.json": "18e977b3a4523ed9437478acb09eb116384d5f23187039c8e6ae32b30a5f7db5",
}


def experiment_protocol(source_dependencies):
    return {
        "experiment": EXPERIMENT,
        "model": "option05_scalar_candidate_causal_vertical_branch_states",
        "source_model_modified": False,
        "isolated_change": {
            "location": "five RKAN recurrent branch substates during lattice traversal",
            "baseline": "q_i from the immediately preceding snake site",
            "variant": "q_i_chain + q_i_previous_row_same_x",
            "trainable_parameters_added": 0,
            "cell_equations_modified": False,
            "row_turn_policy": "retain literal doubling when chain and upper predecessors coincide",
            "paper_transfer_boundary": (
                "TKAN gives every RKAN branch a recurrent submemory and multidimensional RNNs use causal spatial predecessor states; summing TKAN branch substates across two lattice directions is a new NQS hypothesis"
            ),
            "unchanged": [
                "scalar KAN-to-candidate coupling and its initialization",
                "context-aware branch kernels",
                "fixed vertical main-hidden frontier",
                "main cell state remains chain-only",
                "all cell weights, branch functions, and heads",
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
            "beat_scalar_winner": SCALAR_WINNER_LAST_10_ENERGY_PER_SITE,
            "complete_stage1_beat_moss": MOSS_LAST_10_ENERGY_PER_SITE,
            "direction": "lower_is_better",
        },
        "energy_row_semantics": "row k is sampled before optimizer update k; row 500 is after 499 updates",
        "source_dependencies": source_dependencies,
    }
