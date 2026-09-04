"""Locked paired-seed J1-J2 protocol for Moss/shared-WavKAN comparisons."""


ORIGINAL_MOSS = "original_moss_h70"
WAVKAN_CANDIDATE = "wavkan_candidate_W"
WAVKAN_UPDATE = "wavkan_update_Wg"
WAVKAN_CARRY = "wavkan_carry_Wmerge"
ARMS = (ORIGINAL_MOSS, WAVKAN_CANDIDATE, WAVKAN_UPDATE, WAVKAN_CARRY)

LATTICE_SIZE = 10
HIDDEN_UNITS = 70
LOCAL_HILBERT_SIZE = 2
SAMPLES = 100
ORIGINAL_STEPS = 2000
WAVKAN_STEPS = 500
LEARNING_RATE = 5e-4
SEEDS = (1584, 3353, 5808)
SEED_SELECTION_METHOD = (
    "Python secrets.SystemRandom sample without replacement from integers "
    "1000 through 9999; values sorted only for execution order"
)
WAVELET_FAMILY = "real_morlet"
WAVELETS_PER_EDGE = 1
MORLET_OMEGA0 = 5.0
WAVELET_INITIALIZER_OFFSET = 3000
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
        "steps": ORIGINAL_STEPS,
    },
    WAVKAN_CANDIDATE: {
        "cell": "MDPeriodic",
        "source_directory": "arms/wavkan_candidate_W/source",
        "replacement": "W",
        "isolated_change": (
            "candidate W replaced by shared-scale/translation Morlet WavKAN"
        ),
        "parameter_formula": "12*H^2+24*H+4",
        "parameter_count": SHARED_WAVKAN_PARAMETER_COUNT,
        "nontrainable_count": 0,
        "steps": WAVKAN_STEPS,
    },
    WAVKAN_UPDATE: {
        "cell": "MDPeriodic",
        "source_directory": "arms/wavkan_update_Wg/source",
        "replacement": "Wg",
        "isolated_change": (
            "update Wg replaced by shared-scale/translation Morlet WavKAN"
        ),
        "parameter_formula": "12*H^2+24*H+4",
        "parameter_count": SHARED_WAVKAN_PARAMETER_COUNT,
        "nontrainable_count": 0,
        "steps": WAVKAN_STEPS,
    },
    WAVKAN_CARRY: {
        "cell": "MDPeriodic",
        "source_directory": "arms/wavkan_carry_Wmerge/source",
        "replacement": "Wmerge",
        "isolated_change": (
            "carry Wmerge replaced by shared-scale/translation Morlet WavKAN"
        ),
        "parameter_formula": "12*H^2+24*H+4",
        "parameter_count": SHARED_WAVKAN_PARAMETER_COUNT,
        "nontrainable_count": 0,
        "steps": WAVKAN_STEPS,
    },
}

EXPERIMENT = (
    "moss_shared_wavkan_j1j2_j2p5_multiseed_l10_h70_s100_"
    "original_t2000_wav_t500_lr5e4_seeds1584_3353_5808_gpu_20260904"
)


def steps_for_arm(arm):
    return ARM_CONFIGS[arm]["steps"]


def wavelet_initializer_seed(seed):
    return WAVELET_INITIALIZER_OFFSET + int(seed)


def experiment_protocol(source_dependencies, arm, seed, initialization_metadata):
    if seed not in SEEDS:
        raise ValueError(f"seed {seed} is outside the locked set {SEEDS}")
    config = ARM_CONFIGS[arm]
    steps = steps_for_arm(arm)
    replacement = config["replacement"]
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
        "legacy_train_dispatch_label": "AFHeisenberg",
        "legacy_dispatch_is_monkeypatched_to_j1j2": True,
        "hidden_units": HIDDEN_UNITS,
        "local_hilbert_size": LOCAL_HILBERT_SIZE,
        "samples_per_step": SAMPLES,
        "steps": steps,
        "original_steps": ORIGINAL_STEPS,
        "wavkan_steps": WAVKAN_STEPS,
        "mixed_step_budget_requested": True,
        "matched_step_comparison": 500,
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
        "wavelet_family": WAVELET_FAMILY if replacement else None,
        "wavelets_per_edge": WAVELETS_PER_EDGE if replacement else None,
        "morlet_omega0": MORLET_OMEGA0 if replacement else None,
        "wavelet_initializer_seed": (
            wavelet_initializer_seed(seed) if replacement else None
        ),
        "wavelet_initializer_rule": (
            "run seed plus 3000; uniform amplitudes in +/-1/sqrt(input_dim)"
            if replacement
            else None
        ),
        "wavelet_scale_parameterization": (
            "direct trainable scale initialized to one" if replacement else None
        ),
        "wavelet_parameter_sharing": (
            "one trainable scale and translation per output, shared across all input edges"
            if replacement
            else None
        ),
        "wavelet_amplitudes_per_edge": True if replacement else None,
        "parameter_difference_from_original": 2 * HIDDEN_UNITS if replacement else 0,
        "near_parameter_matched_to_original": True,
        "wavelet_output_bias": False if replacement else None,
        "wavelet_batch_normalization": False if replacement else None,
        "wavelet_base_path": False if replacement else None,
        "wavelet_defensive_epsilon": False if replacement else None,
        "wavelet_clipping_or_repair": False if replacement else None,
        "official_wavkan_deviations": (
            [
                "BatchNorm omitted to preserve autoregressive batch independence",
                "registered but inactive weight1 omitted",
                "output bias omitted because Moss candidate/update biases are retained and carry is bias-free",
                "scale and translation tied across input edges within each output to match parameter budget",
            ]
            if replacement
            else []
        ),
        "seed_count": len(SEEDS),
        "seed_set": list(SEEDS),
        "seed_selection_method": SEED_SELECTION_METHOD,
        "seed": seed,
        "same_seed_used_for_all_models": True,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "annealing": False,
        "temperature": 0.0,
        "energy_row_semantics": (
            "row k is the local-energy sample used by optimizer update k; "
            f"the final checkpoint is after update {steps}"
        ),
        "independent_post_checkpoint_evaluation": False,
        "initialization_metadata": initialization_metadata,
        "source_dependencies": source_dependencies,
    }
