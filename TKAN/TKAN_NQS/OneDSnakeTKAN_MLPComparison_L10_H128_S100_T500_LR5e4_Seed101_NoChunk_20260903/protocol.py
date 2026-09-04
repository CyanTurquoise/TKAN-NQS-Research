"""Locked native-KAN versus matched-MLP one-branch TKAN_NQS protocol."""

from model import ARMS, KAN_ARM, MLP_ARM


EXPERIMENT = "one_branch_tkan_nqs_kan_vs_mlp_l10_seed101_20260903"
LATTICE_SIZE = 10
UNITS = 128
SUB_INPUT_DIM = 2
SUB_OUTPUT_DIM = 2
MLP_HIDDEN_UNITS = 8
EXPECTED_PARAMETER_COUNT = 51_250
EXPECTED_BRANCH_TRAINABLES = 34
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
EVALUATION_SAMPLES = 2_000
EVALUATION_SEED = 1901


def experiment_protocol(arm, source_dependencies, initialization_summary):
    return {
        "experiment": EXPERIMENT,
        "arm": arm,
        "arms": list(ARMS),
        "model": (
            "UnclippedKANSnakeTKANNQS"
            if arm == KAN_ARM
            else "MLPSnakeTKANNQS"
        ),
        "intervention": (
            "native one-branch KAN control"
            if arm == KAN_ARM
            else "replace only the one 2-to-2 KAN sub-layer with a 2-to-8-to-2 MLP"
        ),
        "branch_kind": "KANLinear" if arm == KAN_ARM else "traditional_mlp",
        "branch_contract": [SUB_INPUT_DIM, SUB_OUTPUT_DIM],
        "mlp_hidden_units": MLP_HIDDEN_UNITS if arm == MLP_ARM else None,
        "branch_trainables": EXPECTED_BRANCH_TRAINABLES,
        "initialization_summary": initialization_summary,
        "lattice_size": LATTICE_SIZE,
        "num_spins": LATTICE_SIZE * LATTICE_SIZE,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg_full",
        "j": 1.0,
        "num_bonds": 2 * LATTICE_SIZE * LATTICE_SIZE,
        "units": UNITS,
        "sub_kan_input_dim": SUB_INPUT_DIM,
        "sub_kan_output_dim": SUB_OUTPUT_DIM,
        "tkan_branches": 1,
        "samples_per_step": TRAIN_SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "training_diagonal_weight": 1.0,
        "training_off_diagonal_weight": 1.0,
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
        "connected_configurations_per_step": TRAIN_SAMPLES
        * 2
        * LATTICE_SIZE
        * LATTICE_SIZE,
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; full Heisenberg energy "
            "drives the gradient and components are stop-gradient diagnostics"
        ),
        "independent_post_checkpoint_evaluation": True,
        "evaluation_samples": EVALUATION_SAMPLES,
        "evaluation_seed": EVALUATION_SEED,
        "evaluation_batching": "single full 2000-sample by 200-bond call",
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "source_dependencies": source_dependencies,
    }
