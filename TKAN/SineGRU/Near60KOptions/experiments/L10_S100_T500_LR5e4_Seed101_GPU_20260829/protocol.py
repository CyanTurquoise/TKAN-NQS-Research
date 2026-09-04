"""Locked protocol for the two near-60K SineGRU options."""


EXPERIMENT = "sinegru_near60k_options_l10_s100_t500_lr5e4_seed101_gpu_20260829"
LATTICE_SIZE = 10
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 10
VARIANTS = {
    "branch_d12": {
        "model": "PeriodicBranchD12SineGRUNQS",
        "hidden_units": 64,
        "branch_input_dim": 4,
        "branch_output_dim": 12,
        "grid_size": 8,
        "num_branches": 5,
        "parameter_count": 59_880,
        "isolated_change": "D: 8 -> 12",
    },
    "hidden_h66": {
        "model": "PeriodicHiddenH66SineGRUNQS",
        "hidden_units": 66,
        "branch_input_dim": 4,
        "branch_output_dim": 8,
        "grid_size": 8,
        "num_branches": 5,
        "parameter_count": 59_832,
        "isolated_change": "H: 64 -> 66",
    },
}


def experiment_protocol(
    variant,
    lattice_size,
    samples,
    steps,
    learning_rate,
    seed,
    source_dependencies,
):
    architecture = VARIANTS[variant]
    num_spins = lattice_size * lattice_size
    num_bonds = 2 * num_spins
    return {
        "experiment": EXPERIMENT,
        "variant": variant,
        **architecture,
        "source_model_modified": False,
        "parent_model": "PeriodicSineGRUNQS",
        "lattice_size": lattice_size,
        "num_spins": num_spins,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg",
        "j": 1.0,
        "num_bonds": num_bonds,
        "samples_per_step": samples,
        "steps": steps,
        "learning_rate": learning_rate,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": None,
        "seed": seed,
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
