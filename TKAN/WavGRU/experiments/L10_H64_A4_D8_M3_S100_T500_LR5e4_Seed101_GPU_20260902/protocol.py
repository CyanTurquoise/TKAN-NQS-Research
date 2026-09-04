"""Locked protocol for the one-seed periodic Morlet WavGRU GPU experiment."""


EXPERIMENT = "wavgru_l10_h64_a4_d8_m3_s100_t500_lr5e4_seed101_gpu_20260902"
LATTICE_SIZE = 10
HIDDEN_UNITS = 64
BRANCH_INPUT_DIM = 4
BRANCH_OUTPUT_DIM = 8
WAVELET_FAMILY = "real_morlet"
NUM_WAVELETS = 3
MORLET_OMEGA0 = 5.0
NUM_BRANCHES = 5
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 10
EXPECTED_PARAMETER_COUNT = 56_540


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
        "model": "PeriodicWavGRUNQS",
        "parent_sinegru_modified": False,
        "isolated_change": "five_SineKAN_transforms_to_parameter_matched_Morlet_WavKAN",
        "lattice_size": lattice_size,
        "num_spins": num_spins,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg",
        "j": 1.0,
        "num_bonds": num_bonds,
        "hidden_units": HIDDEN_UNITS,
        "branch_input_dim": BRANCH_INPUT_DIM,
        "branch_output_dim": BRANCH_OUTPUT_DIM,
        "wavelet_family": WAVELET_FAMILY,
        "wavelets_per_edge": NUM_WAVELETS,
        "morlet_omega0": MORLET_OMEGA0,
        "scale_parameterization": "exp_log_scale_plus_keras_epsilon",
        "wavelet_normalization": None,
        "batch_normalization": False,
        "wavelet_output_bias": True,
        "wavelet_parameters_per_branch": 296,
        "wavelet_parameters_total": 1_480,
        "official_wavkan_deviations": [
            "three_wavelets_per_edge_for_parameter_matching",
            "output_bias_for_exact_branch_parameter_matching",
            "BatchNorm_omitted_for_NQS_batch_independence",
            "positive_log_scale_for_numerical_stability",
        ],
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
