"""Locked H118 option-5 versus H64 parityAffect protocol."""


LATTICE_SIZE = 10
TRAIN_SAMPLES = 100
STEPS = 200
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 1

TKAN_UNITS = 118
RNN_UNITS = 64
TKAN_OPTION_ID = "option_05_wide_sine"
ARMS = ("tkan_h118", "rnn_h64")
EXPECTED_PARAMETERS = {
    "tkan_h118": 49_908,
    "rnn_h64": 50_564,
}
NUM_BONDS = 2 * LATTICE_SIZE * LATTICE_SIZE
CONNECTED_CONFIGURATIONS_PER_UPDATE = TRAIN_SAMPLES * NUM_BONDS


def experiment_protocol(arm, model_config, parameter_count, source_dependencies):
    return {
        "experiment": "option05_h118_no_chunk_vs_parityaffect_rnnh64_l10",
        "arm": arm,
        "model_config": model_config,
        "lattice_size": LATTICE_SIZE,
        "num_spins": LATTICE_SIZE * LATTICE_SIZE,
        "num_bonds": NUM_BONDS,
        "boundary_condition": "periodic",
        "hamiltonian": "square_heisenberg",
        "j1": 1.0,
        "j2": 0.0,
        "samples_per_step": TRAIN_SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "seed": SEED,
        "local_energy_batching": "all_samples_all_bonds",
        "connected_configurations_per_update": CONNECTED_CONFIGURATIONS_PER_UPDATE,
        "marshall_sign": False,
        "u1_symmetry": False,
        "c4v_symmetry": False,
        "print_every": PRINT_EVERY,
        "parameter_count": parameter_count,
        "evaluation_performed": False,
        "source_dependencies": source_dependencies,
    }
