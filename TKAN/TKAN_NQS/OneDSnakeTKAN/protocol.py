"""Fixed protocol for the isolated L=10 one-dimensional snake TKAN tests."""


LATTICE_SIZE = 10
UNITS = 128
SUB_KAN_INPUT_DIM = 2
SUB_KAN_OUTPUT_DIM = 2
SEED = 101

TEST_STEPS = 10
FORMER_L10_STAGE_STEPS = 52_208
TRAIN_SAMPLES = 100
ENERGY_SAMPLE_CHUNK = 2
BOND_CHUNK = 32
LEARNING_RATE = 5e-5
EVALUATION_SAMPLES = 10_000
EVALUATION_CHUNK = 20
PRINT_EVERY = 1
J1 = 1.0
J2 = 0.5


def experiment_protocol(system, steps=TEST_STEPS):
    return {
        "model": "one_dimensional_snake_tkan_nqs",
        "tkan_branches": 1,
        "sub_kan_input_dim": SUB_KAN_INPUT_DIM,
        "sub_kan_output_dim": SUB_KAN_OUTPUT_DIM,
        "scan": "y_major_serpentine",
        "input": "zero_bos_then_previous_spin_one_hot",
        "system": system,
        "lattice_size": LATTICE_SIZE,
        "boundary_condition": "periodic",
        "j1": J1,
        "j2": 0.0 if system == "heisenberg" else J2,
        "units": UNITS,
        "seed": SEED,
        "steps": steps,
        "former_l10_stage_steps": FORMER_L10_STAGE_STEPS,
        "samples_per_step": TRAIN_SAMPLES,
        "energy_sample_chunk": ENERGY_SAMPLE_CHUNK,
        "bond_chunk": BOND_CHUNK,
        "learning_rate": LEARNING_RATE,
        "evaluation_samples": EVALUATION_SAMPLES,
        "evaluation_chunk": EVALUATION_CHUNK,
    }
