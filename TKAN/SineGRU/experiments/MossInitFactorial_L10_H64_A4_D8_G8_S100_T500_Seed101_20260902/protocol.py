"""Locked seed-101 SineGRU Moss-compatible initialization factorial."""


NATIVE_NATIVE = "native_recurrent_native_heads"
MOSS_RECURRENT = "moss_recurrent_native_heads"
MOSS_HEADS = "native_recurrent_moss_heads"
MOSS_FULL = "moss_recurrent_moss_heads"

ARMS = (
    NATIVE_NATIVE,
    MOSS_RECURRENT,
    MOSS_HEADS,
    MOSS_FULL,
)

ARM_CONFIGS = {
    NATIVE_NATIVE: {
        "recurrent_initialization": "native",
        "head_initialization": "native",
        "factorial_role": "native SineGRU control",
    },
    MOSS_RECURRENT: {
        "recurrent_initialization": "moss",
        "head_initialization": "native",
        "factorial_role": "Moss recurrent-compatible paths only",
    },
    MOSS_HEADS: {
        "recurrent_initialization": "native",
        "head_initialization": "moss",
        "factorial_role": "Moss probability and phase heads only",
    },
    MOSS_FULL: {
        "recurrent_initialization": "moss",
        "head_initialization": "moss",
        "factorial_role": "full Moss-compatible initialization package",
    },
}

EXPERIMENT = "sinegru_moss_compatible_initialization_factorial_seed101"
LATTICE_SIZE = 10
HIDDEN_UNITS = 64
BRANCH_INPUT_DIM = 4
BRANCH_OUTPUT_DIM = 8
GRID_SIZE = 8
NUM_BRANCHES = 5
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
EVALUATION_SEED = 1901
EVALUATION_SAMPLES = 2_000
EXPECTED_PARAMETER_COUNT = 56_540


def experiment_protocol(source_dependencies, arm, initialization_metadata):
    config = ARM_CONFIGS[arm]
    num_spins = LATTICE_SIZE * LATTICE_SIZE
    num_bonds = 2 * num_spins
    return {
        "experiment": EXPERIMENT,
        "arm": arm,
        "arm_order": list(ARMS),
        **config,
        "model": "PeriodicSineGRUNQS",
        "source_model_modified": False,
        "initialization_intervention_only": True,
        "moss_mapping": {
            "candidate_hidden_kernel": "MDPeriodic.W[8:, :]",
            "update_hidden_kernel": "MDPeriodic.Wg[8:, :]",
            "candidate_bias": "MDPeriodic.b",
            "update_bias": "MDPeriodic.bg",
            "merge_kernel": "MDPeriodic.Wmerge",
            "amplitude_head": "periodic_cMDRNNWavefunction.dense",
            "phase_head": "periodic_cMDRNNWavefunction.dense_phase",
        },
        "held_native_and_paired": [
            "branch_spin_kernel",
            "branch_state_kernel",
            "branch_state_coefficients",
            "candidate_spin_weight",
            "update_spin_weight",
            "all five SineKAN amplitude kernels and biases",
            "SineKAN frequencies and fixed phases",
        ],
        "lattice_size": LATTICE_SIZE,
        "num_spins": num_spins,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg",
        "j": 1.0,
        "num_bonds": num_bonds,
        "hidden_units": HIDDEN_UNITS,
        "branch_input_dim": BRANCH_INPUT_DIM,
        "branch_output_dim": BRANCH_OUTPUT_DIM,
        "grid_size": GRID_SIZE,
        "num_branches": NUM_BRANCHES,
        "samples_per_step": TRAIN_SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": None,
        "seed_count": 1,
        "seed": SEED,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "local_energy_batching": "all_samples_all_bonds",
        "connected_configurations_per_step": TRAIN_SAMPLES * num_bonds,
        "probability_clipping": False,
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; the checkpoint is "
            "after update 500"
        ),
        "independent_post_checkpoint_evaluation": True,
        "evaluation_seed": EVALUATION_SEED,
        "evaluation_samples": EVALUATION_SAMPLES,
        "evaluation_batching": "single full 2000-sample by 200-bond batch",
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "initialization_metadata": initialization_metadata,
        "source_dependencies": source_dependencies,
    }
