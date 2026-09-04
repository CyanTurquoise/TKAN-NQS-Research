"""Locked protocols for three causal-context path ablations."""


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
EXPECTED_PARAMETER_COUNT = 57_828
EXPERIMENT = "option05_causal_context_paths_l10_h128_s100_t500_seed101_no_chunk_20260825"

PARENT_LAST_10_ENERGY_PER_SITE = -0.5744965286254883
FIXED_VERTICAL_LAST_10_ENERGY_PER_SITE = -0.5831302528381348
MOSS_LAST_10_ENERGY_PER_SITE = -0.6533686981201171

ARM_CONFIGS = {
    "phase_only_vertical_context": {
        "model": "option_05_wide_sine_phase_only_vertical_context",
        "location": "phase-head input only",
        "baseline": "phase_head(current_hidden)",
        "variant": "phase_head(current_hidden + distinct_causal_upper_hidden)",
        "unchanged": [
            "cell recurrence and all recurrent states",
            "probability head and every conditional probability",
            "ancestral sampler at fixed weights",
            "five SineKAN branches and output gate",
        ],
    },
    "probability_only_vertical_context": {
        "model": "option_05_wide_sine_probability_only_vertical_context",
        "location": "probability-head input only",
        "baseline": "probability_head(current_hidden)",
        "variant": "probability_head(current_hidden + distinct_causal_upper_hidden)",
        "unchanged": [
            "cell recurrence and all recurrent states",
            "phase-head input and phase convention",
            "five SineKAN branches and output gate",
        ],
    },
    "row_turn_corrected_vertical_hidden": {
        "model": "option_05_wide_sine_row_turn_corrected_vertical_hidden",
        "location": "main recurrent hidden input at nine later-row starts",
        "baseline": "chain_hidden + upper_hidden, which equals 2 * upper_hidden at row starts",
        "variant": "upper_hidden once at row starts; unchanged sum elsewhere",
        "unchanged": [
            "previous spin input",
            "cell state and five branch states",
            "cell and candidate equations",
            "probability and phase heads",
            "five SineKAN branches and output gate",
        ],
    },
}

EXPECTED_SOURCE_HASHES = {
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py": (
        "62718326d926b8a4d0ac18d10d23f82313e4f7534ba7e8eacbbc1e6479d2c1e8"
    ),
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/experimental_tkan.py": (
        "1493c6d06c0fca75d5f54ce052468661591540fb5263b6fe540f048bc2cf949c"
    ),
    "TKAN/TKAN_NQS/Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825/vertical_hidden_model.py": (
        "ea645d678b1ab33819a7208eeb06e6c01207f3a1855f4551888030c26935b4ab"
    ),
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": (
        "9d0ec0574343009f7d5b2b611c3260cebdf102ea903fe7dcfb174fa9aa9c560c"
    ),
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": (
        "8f132462fab4807f8d89840e9bcc0d6cc229d94492f6575ce7b96a549e9ad169"
    ),
    "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825/wide_sinekan/training.csv": (
        "63199380384f99e0a85e6e2da9bbc442f960ef539f40025ef8ca5d7b6d318049"
    ),
    "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825/wide_sinekan/result.json": (
        "ce5363cd5c96c09f3af51d21b1008aeee4b5b586050876fc2adaa8fe501fa7ff"
    ),
    "TKAN/TKAN_NQS/Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_vertical_hidden_l10_h128_s100_t500_seed101_no_chunk_20260825/training.csv": (
        "fb43caeed8fa4f9934d25d65ec334a7ad940af16018ba5adbe529f2865051ecd"
    ),
    "TKAN/TKAN_NQS/Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_vertical_hidden_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json": (
        "076cfc5b02574d968d311da3429201ed2979c5c6db2921e11f12d65bdd3be0d4"
    ),
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/training.csv": (
        "ff618237868a66a3ed8722ad74edd7854a8f52f8dae0352dc7d0f6a4f4644275"
    ),
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/result.json": (
        "18e977b3a4523ed9437478acb09eb116384d5f23187039c8e6ae32b30a5f7db5"
    ),
}


def experiment_protocol(arm_id, source_dependencies):
    arm = ARM_CONFIGS[arm_id]
    context_definition = (
        "previous-row same-x hidden; omitted at row starts where that site is already the chain predecessor"
    )
    if arm_id == "row_turn_corrected_vertical_hidden":
        context_definition = (
            "at later-row starts use the coincident upper and chain predecessor once; elsewhere use their sum"
        )
    return {
        "experiment": EXPERIMENT,
        "arm_id": arm_id,
        "model": arm["model"],
        "source_model_modified": False,
        "isolated_change": {
            "location": arm["location"],
            "baseline": arm["baseline"],
            "variant": arm["variant"],
            "causal_upper_definition": context_definition,
            "trainable_parameters_added": 0,
            "unchanged": arm["unchanged"],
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
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "global_spin_flip_z2": False,
        "evaluation_performed": False,
        "primary_metric": "last_10_mean_energy_per_site",
        "advance_gate": {
            "beat_option05_parent": PARENT_LAST_10_ENERGY_PER_SITE,
            "beat_fixed_vertical_hidden": FIXED_VERTICAL_LAST_10_ENERGY_PER_SITE,
            "complete_stage1_beat_moss": MOSS_LAST_10_ENERGY_PER_SITE,
            "direction": "lower_is_better",
        },
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; row 500 is after 499 updates"
        ),
        "source_dependencies": source_dependencies,
    }
