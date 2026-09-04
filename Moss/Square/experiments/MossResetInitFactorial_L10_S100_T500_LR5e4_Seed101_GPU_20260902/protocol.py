"""Locked seed-101 reset-by-initialization factorial protocol."""


RESET_OFF_TIED = "reset_off_tied"
RESET_OFF_INDEPENDENT = "reset_off_independent"
RESET_ON_TIED = "reset_on_tied"
RESET_ON_INDEPENDENT = "reset_on_independent"
ARMS = (
    RESET_OFF_TIED,
    RESET_OFF_INDEPENDENT,
    RESET_ON_TIED,
    RESET_ON_INDEPENDENT,
)
ARM_CONFIGS = {
    RESET_OFF_TIED: {
        "reset_alpha": 0.0,
        "initialization_mode": "moss_tied",
        "factorial_role": "Moss-equivalent control",
    },
    RESET_OFF_INDEPENDENT: {
        "reset_alpha": 0.0,
        "initialization_mode": "independent",
        "factorial_role": "initialization-only intervention",
    },
    RESET_ON_TIED: {
        "reset_alpha": 1.0,
        "initialization_mode": "moss_tied",
        "factorial_role": "reset-only intervention under Moss initialization",
    },
    RESET_ON_INDEPENDENT: {
        "reset_alpha": 1.0,
        "initialization_mode": "independent",
        "factorial_role": "combined reset and independent initialization",
    },
}

EXPERIMENT = "moss_reset_initialization_factorial_l10_seed101_gpu_20260902"
CELL = "MDFactorialDirectGRU"
HIDDEN_UNITS = 70
ALLOCATED_PARAMETER_COUNT = 80_574
MOSS_ACTIVE_PARAMETER_COUNT = 60_344
LATTICE_SIZE = 10
SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101


def experiment_protocol(source_dependencies, arm, initialization_metadata):
    config = ARM_CONFIGS[arm]
    active_count = (
        MOSS_ACTIVE_PARAMETER_COUNT
        if config["reset_alpha"] == 0.0
        else ALLOCATED_PARAMETER_COUNT
    )
    return {
        "experiment": EXPERIMENT,
        "arm": arm,
        "arm_order": list(ARMS),
        **config,
        "cell": CELL,
        "hidden_units": HIDDEN_UNITS,
        "parameter_formula": "16*H^2+31*H+4",
        "allocated_parameter_count": ALLOCATED_PARAMETER_COUNT,
        "active_forward_parameter_count": active_count,
        "nontrainable_parameter_count": 0,
        "source_model_modified": True,
        "isolated_factors": [
            "fixed reset alpha in {0,1}",
            "candidate-update initialization in {Moss-tied,independent}",
        ],
        "reset_equation": "r_eff = 1 + alpha * (sigmoid(C Wr + br) - 1)",
        "preserved_interface": "four_spin_inputs_and_four_hidden_states",
        "lattice_size_x": LATTICE_SIZE,
        "lattice_size_y": LATTICE_SIZE,
        "num_spins": LATTICE_SIZE**2,
        "boundary_condition": "periodic",
        "hamiltonian": "nearest-neighbour square AF Heisenberg",
        "coupling_j": 1.0,
        "num_bonds": 2 * LATTICE_SIZE**2,
        "samples_per_step": SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": [-10.0, 10.0],
        "seed_count": 1,
        "seed": SEED,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "annealing": False,
        "temperature": 0.0,
        "probability_clip": [1e-10, 1.0],
        "local_energy_batching": "all 100 samples by all 200 bonds",
        "connected_configurations_per_step": SAMPLES * 2 * LATTICE_SIZE**2,
        "energy_row_semantics": (
            "row k is the local-energy sample used by optimizer update k; "
            "the final checkpoint is after update 500"
        ),
        "independent_post_checkpoint_evaluation": True,
        "evaluation_samples": 2_000,
        "evaluation_chunk_size": 100,
        "initialization_metadata": initialization_metadata,
        "source_dependencies": source_dependencies,
    }
