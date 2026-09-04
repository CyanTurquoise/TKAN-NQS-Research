"""Locked seed-101 cumulative Moss-initialization package sequence."""


MOSS_PACKAGE = "moss_package"
INDEPENDENT_HEADS = "independent_heads"
INDEPENDENT_HEADS_MERGE = "independent_heads_merge"
FULLY_INDEPENDENT_PACKAGE = "fully_independent_package"
ARMS = (
    MOSS_PACKAGE,
    INDEPENDENT_HEADS,
    INDEPENDENT_HEADS_MERGE,
    FULLY_INDEPENDENT_PACKAGE,
)
ARM_CONFIGS = {
    MOSS_PACKAGE: {
        "package_stage": 0,
        "cumulative_change": "none; factorial-D Moss package control",
    },
    INDEPENDENT_HEADS: {
        "package_stage": 1,
        "cumulative_change": "replace amplitude and phase head initialization",
    },
    INDEPENDENT_HEADS_MERGE: {
        "package_stage": 2,
        "cumulative_change": "stage 1 plus replace Wmerge initialization",
    },
    FULLY_INDEPENDENT_PACKAGE: {
        "package_stage": 3,
        "cumulative_change": "stage 2 plus replace candidate kernel and bias initialization",
    },
}

EXPERIMENT = "moss_initialization_package_sequence_l10_seed101_gpu_20260902"
CELL = "MDFactorialDirectGRU"
HIDDEN_UNITS = 70
ALLOCATED_PARAMETER_COUNT = 80_574
LATTICE_SIZE = 10
SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101


def experiment_protocol(source_dependencies, arm, initialization_metadata):
    config = ARM_CONFIGS[arm]
    return {
        "experiment": EXPERIMENT,
        "arm": arm,
        "arm_order": list(ARMS),
        **config,
        "cell": CELL,
        "hidden_units": HIDDEN_UNITS,
        "reset_alpha": 1.0,
        "update_initialization": "fixed independent update from factorial D",
        "reset_initialization": "fixed reset tensors from factorial D",
        "parameter_formula": "16*H^2+31*H+4",
        "allocated_parameter_count": ALLOCATED_PARAMETER_COUNT,
        "active_forward_parameter_count": ALLOCATED_PARAMETER_COUNT,
        "nontrainable_parameter_count": 0,
        "sequence_is_cumulative": True,
        "sequence_order_dependence": True,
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
