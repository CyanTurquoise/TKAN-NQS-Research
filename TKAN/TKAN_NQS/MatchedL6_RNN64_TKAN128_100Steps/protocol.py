"""Matched fresh-start L6 comparison protocol."""


LATTICE_SIZE = 6
SEED = 101
STEPS = 100
TRAIN_SAMPLES = 100
ENERGY_SAMPLE_CHUNK = 2
BOND_CHUNK = 32
LEARNING_RATE = 5e-4
PRINT_EVERY = 1

RNN_UNITS = 64
TKAN_UNITS = 128
TKAN_BRANCH_CONFIGS = (0, 1, 2, 3, 4)
TKAN_SUB_INPUT_DIM = 2
TKAN_SUB_OUTPUT_DIM = 2


def comparison_protocol(model_name):
    return {
        "comparison": "fresh_l6_parityaffect_rnn64_vs_corrected_tkan128",
        "model": model_name,
        "lattice_size": LATTICE_SIZE,
        "boundary_condition": "periodic",
        "hamiltonian": "square_heisenberg",
        "j1": 1.0,
        "j2": 0.0,
        "seed": SEED,
        "steps": STEPS,
        "samples_per_step": TRAIN_SAMPLES,
        "energy_sample_chunk": ENERGY_SAMPLE_CHUNK,
        "bond_chunk": BOND_CHUNK,
        "learning_rate": LEARNING_RATE,
        "rnn_units": RNN_UNITS,
        "tkan_units": TKAN_UNITS,
        "tkan_branch_configs": list(TKAN_BRANCH_CONFIGS),
        "tkan_sub_input_dim": TKAN_SUB_INPUT_DIM,
        "tkan_sub_output_dim": TKAN_SUB_OUTPUT_DIM,
    }
