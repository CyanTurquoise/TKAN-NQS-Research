"""Locked protocol for the seven sequential TKAN-NQS option runs."""


LATTICE_SIZE = 10
UNITS = 128
TRAIN_SAMPLES = 100
STEPS = 200
LEARNING_RATE = 5e-4
SEED = 101
ENERGY_SAMPLE_CHUNK = 2
BOND_CHUNK = 32
PRINT_EVERY = 1

OPTION_IDS = (
    "option_01_independent_init",
    "option_02_wide_spline",
    "option_03_sine_phase_head",
    "option_04_shallow_sine",
    "option_05_wide_sine",
    "option_06_hybrid",
    "option_07_deep_sine",
)


def experiment_protocol(option_id, structural_config, parameter_count, source_dependencies):
    return {
        "experiment": "sinekan_options_01_to_07_l10_h128_s100_t200_seed101",
        "option_id": option_id,
        "option_number": OPTION_IDS.index(option_id) + 1,
        "structural_config": structural_config,
        "lattice_size": LATTICE_SIZE,
        "num_spins": LATTICE_SIZE * LATTICE_SIZE,
        "boundary_condition": "periodic",
        "hamiltonian": "square_heisenberg",
        "j1": 1.0,
        "j2": 0.0,
        "units": UNITS,
        "samples_per_step": TRAIN_SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "seed": SEED,
        "energy_sample_chunk": ENERGY_SAMPLE_CHUNK,
        "bond_chunk": BOND_CHUNK,
        "print_every": PRINT_EVERY,
        "parameter_count": parameter_count,
        "evaluation_performed": False,
        "source_dependencies": source_dependencies,
    }
