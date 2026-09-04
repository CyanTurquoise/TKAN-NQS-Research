"""Locked position-conditioned option-5 protocol."""


LATTICE_SIZE = 10
UNITS = 128
TRAIN_SAMPLES = 100
STEPS = 200
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 1

ARM_ID = "option_05_position_xy"
NUM_BONDS = 2 * LATTICE_SIZE * LATTICE_SIZE
CONNECTED_CONFIGURATIONS_PER_UPDATE = TRAIN_SAMPLES * NUM_BONDS


def experiment_protocol(structural_config, parameter_count, source_dependencies):
    return {
        "experiment": "option05_position_xy_l10_h128_s100_t200_seed101_no_chunk",
        "arm_id": ARM_ID,
        "reference_arm": "option_05_wide_sine_no_chunk",
        "structural_config": structural_config,
        "lattice_size": LATTICE_SIZE,
        "num_spins": LATTICE_SIZE * LATTICE_SIZE,
        "num_bonds": NUM_BONDS,
        "boundary_condition": "periodic",
        "hamiltonian": "square_heisenberg",
        "j1": 1.0,
        "j2": 0.0,
        "units": UNITS,
        "cell_input_dim": 4,
        "cell_input_alignment": "previous_spin_plus_current_site_position",
        "position_encoding": "absolute_xy_linearly_normalized_to_minus1_plus1",
        "samples_per_step": TRAIN_SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "seed": SEED,
        "local_energy_batching": "all_samples_all_bonds",
        "connected_configurations_per_update": CONNECTED_CONFIGURATIONS_PER_UPDATE,
        "print_every": PRINT_EVERY,
        "parameter_count": parameter_count,
        "evaluation_performed": False,
        "source_dependencies": source_dependencies,
    }
