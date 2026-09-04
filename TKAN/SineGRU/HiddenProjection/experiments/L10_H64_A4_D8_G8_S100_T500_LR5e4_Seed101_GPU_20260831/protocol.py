"""Locked protocol for the one-seed HiddenProjection SineGRU experiment."""


EXPERIMENT = "hidden_projection_l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu_20260831"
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
EXPECTED_PARAMETER_COUNT = 61_660


def experiment_protocol(
    lattice_size,
    samples,
    steps,
    learning_rate,
    seed,
    source_dependencies,
):
    num_spins = lattice_size * lattice_size
    num_bonds = 2 * num_spins
    return {
        "experiment": EXPERIMENT,
        "model": "PeriodicHiddenProjectionSineGRUNQS",
        "source_model_modified": False,
        "parent_model": "PeriodicSineGRUNQS",
        "isolated_change": {
            "branch_hidden_kernel": [5, 256, 4],
            "hidden_context": "concat_four_spatial_hidden_states",
            "hidden_context_dim": 256,
            "branch_input_dim_unchanged": 4,
            "initializer": "GlorotUniform",
            "initializer_seed_offset": 11,
            "trainable_parameters_added_per_branch": 1024,
            "trainable_parameters_added_total": 5120,
            "bias_added": False,
        },
        "lattice_size": lattice_size,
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
        "samples_per_step": samples,
        "steps": steps,
        "learning_rate": learning_rate,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": None,
        "seed": seed,
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "local_energy_batching": "all_samples_all_bonds",
        "connected_configurations_per_step": samples * num_bonds,
        "probability_clipping": False,
        "evaluation_performed": False,
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; the final row is before "
            "the final update and the checkpoint is after it"
        ),
        "source_dependencies": source_dependencies,
    }
