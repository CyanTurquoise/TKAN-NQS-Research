"""Locked SR and MinSR protocols for softmax and square-modulus SineGRU."""


EXPERIMENT = "sinegru_sr_minsr_softmax_mod_l10_h64_s100_t500_seed101_20260830"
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
PRINT_EVERY = 10
EXPECTED_PARAMETER_COUNT = 56_540
DAMPING = 1e-1
CG_MAX_ITERATIONS = 250
CG_RELATIVE_TOLERANCE = 1e-10
SOLVER_DTYPE = "float64"
DIAGNOSTIC_SAMPLES = 100
DIAGNOSTIC_SEED = 1901
VARIANTS = (
    "softmax_sr",
    "softmax_minsr",
    "modulus_sr",
    "modulus_minsr",
)


def experiment_protocol(variant, source_dependencies):
    output, optimizer = variant.split("_")
    return {
        "experiment": EXPERIMENT,
        "variant": variant,
        "probability_output": output,
        "optimizer": optimizer,
        "source_model_modified": False,
        "lattice_size": LATTICE_SIZE,
        "num_spins": LATTICE_SIZE * LATTICE_SIZE,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg",
        "j": 1.0,
        "num_bonds": 2 * LATTICE_SIZE * LATTICE_SIZE,
        "hidden_units": HIDDEN_UNITS,
        "branch_input_dim": BRANCH_INPUT_DIM,
        "branch_output_dim": BRANCH_OUTPUT_DIM,
        "grid_size": GRID_SIZE,
        "num_branches": NUM_BRANCHES,
        "samples_per_step": TRAIN_SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "momentum": None,
        "damping": DAMPING,
        "damping_schedule": "constant",
        "solver_dtype": SOLVER_DTYPE,
        "sr_solver": "matrix_free_conjugate_gradient",
        "cg_max_iterations": CG_MAX_ITERATIONS,
        "cg_relative_tolerance": CG_RELATIVE_TOLERANCE,
        "minsr_solver": "dense_2Ns_sample_space_solve",
        "seed": SEED,
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "parameters_added_by_optimizer": 0,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "gradient_clip": None,
        "probability_clip": None,
        "denominator_epsilon": None,
        "automatic_nan_repair": False,
        "connected_configurations_per_step": (
            TRAIN_SAMPLES * 2 * LATTICE_SIZE * LATTICE_SIZE
        ),
        "diagnostic_samples": DIAGNOSTIC_SAMPLES,
        "diagnostic_seed": DIAGNOSTIC_SEED,
        "energy_row_semantics": (
            "ordinary sampled energy before update k; checkpoint after final update"
        ),
        "comparison_scope": (
            "replacement-only finite-budget test; the natural-gradient learning "
            "rate is deliberately kept at the Adam value and is not optimizer-tuned"
        ),
        "source_dependencies": source_dependencies,
    }
