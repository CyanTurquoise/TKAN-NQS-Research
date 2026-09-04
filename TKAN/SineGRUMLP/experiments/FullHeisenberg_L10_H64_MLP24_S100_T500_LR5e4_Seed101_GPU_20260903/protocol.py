"""Locked protocol for the parameter-matched SineGRUMLP experiment."""


EXPERIMENT = "sinegru_mlp_full_heisenberg_l10_h64_seed101_20260903"
LATTICE_SIZE = 10
HIDDEN_UNITS = 64
BRANCH_INPUT_DIM = 4
BRANCH_OUTPUT_DIM = 8
REPLACED_GRID_SIZE = 8
NUM_BRANCHES = 5
MLP_HIDDEN_UNITS = 24
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
EVALUATION_SEED = 1901
EVALUATION_SAMPLES = 2_000
EXPECTED_PARAMETER_COUNT = 56_540
EXPECTED_BRANCH_PARAMETER_COUNT = 296
REFERENCE_SINEGRU_MODEL_SHA256 = (
    "1789289d67a55c3a442cd8a885a95e1543c8359533c9fd746ce5637c973d5c1a"
)
REFERENCE_SINEGRU_NQS_SHA256 = (
    "989286fd8b83b62492b5f854f52183044fab2dfe842b7ac40853168b12e08967"
)


def experiment_protocol(source_dependencies, initialization_summary):
    num_spins = LATTICE_SIZE * LATTICE_SIZE
    num_bonds = 2 * num_spins
    return {
        "experiment": EXPERIMENT,
        "model": "PeriodicMLPGRUNQS",
        "parent_model": "PeriodicSineGRUNQS",
        "parent_source_modified": False,
        "intervention": "replace only five SineKAN transforms with five MLP transforms",
        "branch_replacement": {
            "input_dim": BRANCH_INPUT_DIM,
            "hidden_dim": MLP_HIDDEN_UNITS,
            "output_dim": BRANCH_OUTPUT_DIM,
            "hidden_activation": "tanh",
            "hidden_bias": False,
            "output_activation": "linear",
            "output_bias": True,
            "trainables_per_branch": EXPECTED_BRANCH_PARAMETER_COUNT,
        },
        "shared_initialization": "bitwise copied from fresh native SineGRU seed 101",
        "initialization_summary": initialization_summary,
        "training_hamiltonian": "square_nearest_neighbour_af_heisenberg_full",
        "training_diagonal_weight": 1.0,
        "training_off_diagonal_weight": 1.0,
        "lattice_size": LATTICE_SIZE,
        "num_spins": num_spins,
        "boundary_condition": "periodic",
        "j": 1.0,
        "num_bonds": num_bonds,
        "hidden_units": HIDDEN_UNITS,
        "branch_input_dim": BRANCH_INPUT_DIM,
        "branch_output_dim": BRANCH_OUTPUT_DIM,
        "replaced_grid_size": REPLACED_GRID_SIZE,
        "num_branches": NUM_BRANCHES,
        "mlp_hidden_units": MLP_HIDDEN_UNITS,
        "samples_per_step": TRAIN_SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": None,
        "probability_clipping": False,
        "chunking": False,
        "fallback": False,
        "seed_count": 1,
        "seed": SEED,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "local_energy_batching": "single full 100-sample by 200-bond call",
        "connected_configurations_per_step": TRAIN_SAMPLES * num_bonds,
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; full Heisenberg energy "
            "drives the gradient and components are stop-gradient diagnostics"
        ),
        "independent_post_checkpoint_evaluation": True,
        "evaluation_hamiltonian": "square_nearest_neighbour_af_heisenberg_full",
        "evaluation_seed": EVALUATION_SEED,
        "evaluation_samples": EVALUATION_SAMPLES,
        "evaluation_batching": "single full 2000-sample by 200-bond call",
        "comparison_unit": "one independently trained seed",
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "source_dependencies": source_dependencies,
    }
