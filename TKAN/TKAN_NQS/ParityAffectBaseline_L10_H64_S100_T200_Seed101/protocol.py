"""Locked protocol for the fresh parityAffect L10 H64 baseline control."""


EXPERIMENT = "parityaffect_baseline_l10_h64_s100_t200_seed101"
ARM = "baseline"
LATTICE_SIZE = 10
UNITS = 64
TRAIN_SAMPLES = 100
STEPS = 200
LEARNING_RATE = 5e-4
SEED = 101
ENERGY_SAMPLE_CHUNK = 2
BOND_CHUNK = 32
PRINT_EVERY = 1

EXPECTED_SOURCE_HASHES = {
    "parityAffect/model.py": "61a75df391773184b4ab67d759cb10a74900c553f4d272ba6f234e4abacb3896",
    "parityAffect/physics.py": "951afdddc79e64f5e2639c2ccaa78582f241af50d46d01dd05491eec1f479683",
    "parityAffect/train.py": "8e4b9d4ddbd95ce879c1eeaec8069f81a8adf984c81d90363aed07f3ea498e40",
}


def experiment_protocol(source_dependencies):
    return {
        "experiment": EXPERIMENT,
        "model": "parityAffect.PeriodicRNN",
        "arm": ARM,
        "external_physics_features": False,
        "lattice_size": LATTICE_SIZE,
        "num_spins": LATTICE_SIZE * LATTICE_SIZE,
        "boundary_condition": "periodic",
        "hamiltonian": "square_heisenberg",
        "j1": 1.0,
        "j2": 0.0,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "units": UNITS,
        "samples_per_step": TRAIN_SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "seed": SEED,
        "energy_sample_chunk": ENERGY_SAMPLE_CHUNK,
        "num_energy_chunks": TRAIN_SAMPLES // ENERGY_SAMPLE_CHUNK,
        "bond_chunk": BOND_CHUNK,
        "print_every": PRINT_EVERY,
        "evaluation_performed": False,
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; row 200 is after 199 updates"
        ),
        "source_dependencies": source_dependencies,
    }
