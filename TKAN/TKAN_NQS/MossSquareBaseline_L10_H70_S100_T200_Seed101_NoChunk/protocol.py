"""Locked former-test protocol for the unchanged Moss Square model."""


EXPERIMENT = "moss_square_baseline_l10_h70_s100_t200_seed101_no_chunk"
LATTICE_SIZE = 10
UNITS = 70
EXPECTED_PARAMETER_COUNT = 60_344
TRAIN_SAMPLES = 100
STEPS = 200
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 1
CHUNK_SIZE = None

EXPECTED_SOURCE_HASHES = {
    "Moss/Square/RNN.py": "e0c9d9948808dca5db7265d387ec1836a01c937ff1bbad76f38fc9bdf51ae65f",
    "Moss/Square/energy.py": "a59890e5f61a6d6e6318b4f9fda576dfe2608cc97d36d0eb004d632ef76064ce",
    "Moss/Square/interactions.py": "63c466615b3f118ee2c4c4777611ff9e24af6149ef5bef30489136e1fecc9021",
    "Moss/Square/symmetries.py": "15ae776423ae295eb4e1859729bc5cd164bbe77d2defe336cc0cf4cfb6618c04",
    "Moss/Square/train.py": "9e9059fe36c7f4f2bfc5e42c7b13ed1b60d6d84f8cfe555e120dd2ecb94bd6ee",
}


def experiment_protocol(source_dependencies):
    return {
        "experiment": EXPERIMENT,
        "source_model": "Moss/Square/RNN.py:periodic_cMDRNNWavefunction",
        "rnn_cell": "MDPeriodic",
        "source_model_modified": False,
        "lattice_size": LATTICE_SIZE,
        "num_spins": LATTICE_SIZE * LATTICE_SIZE,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg",
        "j": 1.0,
        "units": UNITS,
        "expected_parameter_count": EXPECTED_PARAMETER_COUNT,
        "samples_per_step": TRAIN_SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "seed": SEED,
        "chunk_size": CHUNK_SIZE,
        "chunking_enabled": False,
        "local_energy_execution": "one vectorized call over all samples and bonds",
        "gradient_clip": [-10.0, 10.0],
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "tf_dtype": "float32",
        "tensorflow_version_required": "2.17.1",
        "keras_runtime": "legacy tf.keras via TF_USE_LEGACY_KERAS=1",
        "gpu_memory_growth": True,
        "print_every": PRINT_EVERY,
        "evaluation_performed": False,
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; row 200 is after 199 updates"
        ),
        "moss_native_chunk_audit": {
            "model_contains_chunking": False,
            "trainer_default_chunk_size": None,
            "supplied_scaling_launcher_enables_chunking_from_lattice_size": 32,
        },
        "source_dependencies": source_dependencies,
    }
