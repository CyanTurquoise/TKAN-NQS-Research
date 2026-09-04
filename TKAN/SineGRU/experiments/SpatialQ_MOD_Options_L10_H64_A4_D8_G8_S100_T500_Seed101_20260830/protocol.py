"""Locked protocols for three spatial branch-state routing options."""


EXPERIMENT = "spatial_q_mod_options_l10_h64_s100_t500_seed101_20260830"
VARIANTS = ("avg4", "two_dir", "four_dir")
EXPECTED_PARAMETER_COUNTS = {
    "avg4": 56_540,
    "two_dir": 56_740,
    "four_dir": 57_140,
}
LATTICE_SIZE = 10
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 10
DIAGNOSTIC_SAMPLES = 100
DIAGNOSTIC_SEED = 1901


def experiment_protocol(
    variant,
    lattice_size,
    samples,
    steps,
    learning_rate,
    seed,
    source_dependencies,
):
    if variant == "avg4":
        routing = {
            "neighbours": "horizontal, upper, horizontal-wrap, vertical-wrap",
            "fusion": "fixed arithmetic mean divided by four",
            "direction_identity_before_projection": False,
            "additional_parameters": 0,
        }
    elif variant == "two_dir":
        routing = {
            "neighbours": "horizontal and upper",
            "fusion": "separate direction-specific projections and carry coefficients",
            "direction_identity_before_projection": True,
            "additional_parameters": 200,
        }
    else:
        routing = {
            "neighbours": "horizontal, upper, horizontal-wrap, vertical-wrap",
            "fusion": "four separate direction-specific projections and carry coefficients",
            "direction_identity_before_projection": True,
            "additional_parameters": 600,
        }
    num_spins = lattice_size * lattice_size
    return {
        "experiment": EXPERIMENT,
        "variant": variant,
        "model": "SpatialQModulusNQS",
        "source_model_modified": False,
        "q_state_storage": "q_states[(x,y)] shaped [batch,5,8]",
        "q_routing": routing,
        "lattice_size": lattice_size,
        "num_spins": num_spins,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg",
        "j": 1.0,
        "num_bonds": 2 * num_spins,
        "hidden_units": 64,
        "num_branches": 5,
        "branch_input_dim": 4,
        "branch_output_dim": 8,
        "grid_size": 8,
        "samples_per_step": samples,
        "steps": steps,
        "learning_rate": learning_rate,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": None,
        "seed": seed,
        "parameter_count": EXPECTED_PARAMETER_COUNTS[variant],
        "probability_normalization": "raw squared divided by sum raw squared",
        "denominator_epsilon": None,
        "automatic_nan_repair": False,
        "probability_clipping": False,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "local_energy_batching": "all_samples_all_bonds",
        "connected_configurations_per_step": samples * 2 * num_spins,
        "diagnostic_samples": DIAGNOSTIC_SAMPLES,
        "diagnostic_seed": DIAGNOSTIC_SEED,
        "energy_row_semantics": "ordinary energy before update k; checkpoint after update 500",
        "source_dependencies": source_dependencies,
    }
