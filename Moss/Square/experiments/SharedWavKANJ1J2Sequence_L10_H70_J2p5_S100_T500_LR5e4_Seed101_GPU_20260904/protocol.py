"""Locked J1-J2 protocol for original Moss and shared-WavKAN substitutions."""


ORIGINAL_MOSS = "original_moss_h70"
WAVKAN_CANDIDATE = "wavkan_candidate_W"
WAVKAN_UPDATE = "wavkan_update_Wg"
WAVKAN_CARRY = "wavkan_carry_Wmerge"
ARMS = (ORIGINAL_MOSS, WAVKAN_CANDIDATE, WAVKAN_UPDATE, WAVKAN_CARRY)

LATTICE_SIZE = 10
HIDDEN_UNITS = 70
LOCAL_HILBERT_SIZE = 2
SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
WAVELET_FAMILY = "real_morlet"
WAVELETS_PER_EDGE = 1
MORLET_OMEGA0 = 5.0
WAVELET_INITIALIZER_SEED = 3101
J1 = 1.0
J2 = 0.5

ORIGINAL_PARAMETER_COUNT = 12 * HIDDEN_UNITS**2 + 22 * HIDDEN_UNITS + 4
SHARED_WAVKAN_PARAMETER_COUNT = ORIGINAL_PARAMETER_COUNT + 2 * HIDDEN_UNITS

ARM_CONFIGS = {
    ORIGINAL_MOSS: {
        "cell": "MDPeriodic",
        "source_directory": "arms/original_moss/source",
        "replacement": None,
        "isolated_change": "none; fresh original Moss H70 control",
        "parameter_formula": "12*H^2+22*H+4",
        "parameter_count": ORIGINAL_PARAMETER_COUNT,
        "nontrainable_count": 0,
    },
    WAVKAN_CANDIDATE: {
        "cell": "MDPeriodic",
        "source_directory": "arms/wavkan_candidate_W/source",
        "replacement": "W",
        "isolated_change": "candidate W replaced by shared-scale/translation Morlet WavKAN",
        "parameter_formula": "12*H^2+24*H+4",
        "parameter_count": SHARED_WAVKAN_PARAMETER_COUNT,
        "nontrainable_count": 0,
    },
    WAVKAN_UPDATE: {
        "cell": "MDPeriodic",
        "source_directory": "arms/wavkan_update_Wg/source",
        "replacement": "Wg",
        "isolated_change": "update Wg replaced by shared-scale/translation Morlet WavKAN",
        "parameter_formula": "12*H^2+24*H+4",
        "parameter_count": SHARED_WAVKAN_PARAMETER_COUNT,
        "nontrainable_count": 0,
    },
    WAVKAN_CARRY: {
        "cell": "MDPeriodic",
        "source_directory": "arms/wavkan_carry_Wmerge/source",
        "replacement": "Wmerge",
        "isolated_change": "carry Wmerge replaced by shared-scale/translation Morlet WavKAN",
        "parameter_formula": "12*H^2+24*H+4",
        "parameter_count": SHARED_WAVKAN_PARAMETER_COUNT,
        "nontrainable_count": 0,
    },
}

EXPERIMENT = "moss_shared_wavkan_j1j2_j2p5_sequence_l10_h70_s100_t500_lr5e4_seed101_gpu_20260904"


def experiment_protocol(source_dependencies, arm, initialization_metadata):
    config = ARM_CONFIGS[arm]
    return {
        "experiment": EXPERIMENT,
        "arm": arm,
        "arm_order": list(ARMS),
        **config,
        "arms_are_independent_not_cumulative": True,
        "source_model_modified": arm != ORIGINAL_MOSS,
        "preserved_interface": "four_spin_inputs_and_four_hidden_states",
        "preserved_recurrence": (
            "h=u*tanh(candidate+b)+(1-u)*carry with only the declared map replaced"
        ),
        "lattice_size_x": LATTICE_SIZE,
        "lattice_size_y": LATTICE_SIZE,
        "num_spins": LATTICE_SIZE**2,
        "boundary_condition": "periodic",
        "hamiltonian": "periodic square spin-1/2 J1-J2 Heisenberg",
        "j1": J1,
        "j2": J2,
        "j2_over_j1": J2 / J1,
        "j1_bonds": 2 * LATTICE_SIZE**2,
        "j2_bonds": 2 * LATTICE_SIZE**2,
        "num_bonds": 4 * LATTICE_SIZE**2,
        "hamiltonian_change_from_parent": (
            "only VMC local energy changes from nearest-neighbour J1 to J1+0.5*J2; "
            "both diagonal directions are included"
        ),
        "legacy_train_dispatch_label": "AFHeisenberg",
        "hidden_units": HIDDEN_UNITS,
        "local_hilbert_size": LOCAL_HILBERT_SIZE,
        "samples_per_step": SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": [-10.0, 10.0],
        "gradient_clip_semantics": "unchanged original Moss training behavior",
        "probability_clip": [1e-10, 1.0],
        "probability_clip_semantics": "unchanged original Moss wavefunction behavior",
        "chunk_size": None,
        "chunking_active": False,
        "local_energy_batching": "single full 100-sample by 400-bond call",
        "connected_configurations_per_step": SAMPLES * 4 * LATTICE_SIZE**2,
        "wavelet_family": WAVELET_FAMILY if config["replacement"] else None,
        "wavelets_per_edge": WAVELETS_PER_EDGE if config["replacement"] else None,
        "morlet_omega0": MORLET_OMEGA0 if config["replacement"] else None,
        "wavelet_initializer_seed": (
            WAVELET_INITIALIZER_SEED if config["replacement"] else None
        ),
        "wavelet_scale_parameterization": (
            "direct trainable scale initialized to one" if config["replacement"] else None
        ),
        "wavelet_parameter_sharing": (
            "one trainable scale and translation per output, shared across all input edges"
            if config["replacement"]
            else None
        ),
        "wavelet_amplitudes_per_edge": True if config["replacement"] else None,
        "parameter_difference_from_original": (
            2 * HIDDEN_UNITS if config["replacement"] else 0
        ),
        "near_parameter_matched_to_original": True,
        "wavelet_output_bias": False if config["replacement"] else None,
        "wavelet_batch_normalization": False if config["replacement"] else None,
        "wavelet_base_path": False if config["replacement"] else None,
        "wavelet_defensive_epsilon": False if config["replacement"] else None,
        "wavelet_clipping_or_repair": False if config["replacement"] else None,
        "official_wavkan_deviations": (
            [
                "BatchNorm omitted to preserve autoregressive batch independence",
                "registered but inactive weight1 omitted",
                "output bias omitted because Moss candidate/update biases are retained and carry is bias-free",
                "scale and translation tied across input edges within each output to match parameter budget",
            ]
            if config["replacement"]
            else []
        ),
        "seed_count": 1,
        "seed": SEED,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "annealing": False,
        "temperature": 0.0,
        "energy_row_semantics": (
            "row k is the local-energy sample used by optimizer update k; "
            "the final checkpoint is after update 500"
        ),
        "independent_post_checkpoint_evaluation": False,
        "initialization_metadata": initialization_metadata,
        "source_dependencies": source_dependencies,
    }
