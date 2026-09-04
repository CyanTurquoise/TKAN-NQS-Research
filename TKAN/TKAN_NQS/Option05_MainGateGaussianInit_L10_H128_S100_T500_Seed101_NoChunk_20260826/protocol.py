"""Locked protocol for the sigma=0.08 packed-main-gate initialization arm."""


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
MAIN_GATE_GAUSSIAN_STD = 0.08
INPUT_KERNEL_STATELESS_SEED = (SEED, 5201)
RECURRENT_KERNEL_STATELESS_SEED = (SEED, 5202)
EXPERIMENT = (
    "option05_main_gate_gaussian_init_sigma008_"
    "l10_h128_s100_t500_seed101_no_chunk_20260826"
)

CURRENT_WINNER_LAST_10_ENERGY_PER_SITE = -0.649075668334961
MOSS_LAST_10_ENERGY_PER_SITE = -0.6533686981201171

EXPECTED_SOURCE_HASHES = {
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/init_models.py": (
        "49a53b97840a3e9de6979f0d8d3dee60e30b8941f3ab9df1bf11104deb10c420"
    ),
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/protocol.py": (
        "f083c7cbc190d3bad48a185f11f5a1255316d7e2b5924aacf7cca5be89053d0a"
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
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_probability_head_init_fine_l10_h128_s100_t500_seed101_no_chunk_20260826/twelve_hundredths_probability_head/training.csv": (
        "8ffa85e7a12a20f3d6f2c75616ac4cd5131e21c1357c77eb6356bda753b4260a"
    ),
    "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_probability_head_init_fine_l10_h128_s100_t500_seed101_no_chunk_20260826/twelve_hundredths_probability_head/result.json": (
        "cafdba15739d130ecf2d78519ca69343a1c3ccf5ae90b3018a203e15f17b3d07"
    ),
    "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/result.json": (
        "18e977b3a4523ed9437478acb09eb116384d5f23187039c8e6ae32b30a5f7db5"
    ),
}


def experiment_protocol(source_dependencies):
    return {
        "experiment": EXPERIMENT,
        "model": "option05_best_bare_main_gate_gaussian_init_sigma008",
        "source_model_modified": False,
        "isolated_change": {
            "location": "packed main TKAN input and recurrent gate kernels",
            "changed_variables": [
                "cell.kernel",
                "cell.recurrent_kernel",
            ],
            "input_kernel_shape": [2, 3 * UNITS],
            "recurrent_kernel_shape": [UNITS, 3 * UNITS],
            "baseline_initializers": {
                "cell.kernel": "glorot_uniform",
                "cell.recurrent_kernel": "orthogonal",
            },
            "variant_initializer": "stateless iid normal",
            "variant_std": MAIN_GATE_GAUSSIAN_STD,
            "input_kernel_stateless_seed": list(INPUT_KERNEL_STATELESS_SEED),
            "recurrent_kernel_stateless_seed": list(
                RECURRENT_KERNEL_STATELESS_SEED
            ),
            "trainable_parameters_added": 0,
            "unchanged": [
                "all model equations and autoregressive traversal",
                "input, forget, and candidate gate bias blocks",
                "0.12x initialized probability head",
                "phase head",
                "SineKAN frequencies, amplitudes, and branch projections",
                "all zero-initialized context, candidate, cell-write, and spatial adapters",
                "Hamiltonian, optimizer, and VMC estimator",
            ],
            "literature_boundary": (
                "Jreissaty et al. initialize complete vanilla RNN-NQS parameter "
                "sets with a shared Gaussian width; this arm transfers only the "
                "analogous packed main-gate kernels to preserve the tested TKAN "
                "winner and is not a paper reproduction"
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
            "beat_current_winner": CURRENT_WINNER_LAST_10_ENERGY_PER_SITE,
            "complete_stage1_beat_moss": MOSS_LAST_10_ENERGY_PER_SITE,
            "direction": "lower_is_better",
        },
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; "
            "row 500 is after 499 updates"
        ),
        "source_dependencies": source_dependencies,
    }
