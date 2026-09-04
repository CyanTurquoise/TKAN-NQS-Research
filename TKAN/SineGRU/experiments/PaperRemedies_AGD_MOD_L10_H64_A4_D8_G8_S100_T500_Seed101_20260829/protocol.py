"""Locked paper-remedy protocols for the periodic SineGRU NQS."""


EXPERIMENT = "sinegru_paper_remedies_agd_mod_l10_h64_s100_t500_seed101_20260829"
LATTICE_SIZE = 10
HIDDEN_UNITS = 64
BRANCH_INPUT_DIM = 4
BRANCH_OUTPUT_DIM = 8
GRID_SIZE = 8
NUM_BRANCHES = 5
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 10
EXPECTED_PARAMETER_COUNT = 56_540
AGD_INITIAL_TEMPERATURE = 6.0
AGD_DECAY_STEPS = 50
DIAGNOSTIC_SAMPLES = 100
DIAGNOSTIC_SEED = 1901

AGD_PAPER = {
    "title": "Enhanced NQS via Annealed Gradient Descent",
    "authors": "Shiwei Zhou, Yiming Huang, Xiao Yuan, Xiaoxia Cai",
    "arxiv": "2607.18865v2",
    "url": "https://arxiv.org/abs/2607.18865",
    "status": "arXiv preprint",
}

MODULUS_PAPER = {
    "title": "Entanglement and optimization within autoregressive neural quantum states",
    "authors": "Andrew Jreissaty, Hang Zhang, Jairo C. Quijano, Juan Carrasquilla, Roeland Wiersema",
    "journal": "Physical Review Research 8, 013147 (2026)",
    "arxiv": "2509.12365v3",
    "url": "https://arxiv.org/abs/2509.12365",
}


def experiment_protocol(
    variant,
    lattice_size,
    samples,
    steps,
    learning_rate,
    seed,
    agd_initial_temperature,
    agd_decay_steps,
    source_dependencies,
):
    num_spins = lattice_size * lattice_size
    num_bonds = 2 * num_spins
    if variant == "agd":
        paper = AGD_PAPER
        adaptation = {
            "probability_normalization": "softmax",
            "ancestral_sampler": "unchanged p_theta sampler",
            "sample_representation": "100 raw draws compressed to physically distinct configurations",
            "agd_weights": "softmax(stop_gradient(log_probability) / temperature) over unique support",
            "occurrence_counts": "ordinary reported energy only; excluded from AGD weights",
            "weighted_baseline": "sum_i w_i E_loc_i",
            "initial_temperature": agd_initial_temperature,
            "temperature_decay_steps": agd_decay_steps,
            "paper_schedule_basis": "T0=6 and 30000/300000=10 percent decay for the paper 2D J2/J1=0 arm",
            "derived_schedule": "10 percent of 500 steps gives 50 decay steps",
        }
    else:
        paper = MODULUS_PAPER
        adaptation = {
            "probability_normalization": "p_j = raw_j^2 / sum_i raw_i^2",
            "softmax": False,
            "denominator_epsilon": None,
            "nan_replacement": None,
            "phase_head": "unchanged separate Dense(64 to 2) plus pi softsign",
            "initializer": "unchanged SineGRU Glorot probability head",
            "parameters_added": 0,
        }
    return {
        "experiment": EXPERIMENT,
        "variant": variant,
        "paper": paper,
        "paper_reproduction": False,
        "adaptation": adaptation,
        "source_model_modified": False,
        "lattice_size": lattice_size,
        "num_spins": num_spins,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg",
        "j": 1.0,
        "num_bonds": num_bonds,
        "hidden_units": HIDDEN_UNITS,
        "branch_input_dim": BRANCH_INPUT_DIM,
        "branch_output_dim": BRANCH_OUTPUT_DIM,
        "grid_size": GRID_SIZE,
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
        "local_energy_batching": "all_raw_samples_all_bonds",
        "connected_configurations_per_step": samples * num_bonds,
        "probability_clipping": False,
        "automatic_nan_repair": False,
        "diagnostic_samples": DIAGNOSTIC_SAMPLES,
        "diagnostic_seed": DIAGNOSTIC_SEED,
        "energy_row_semantics": (
            "ordinary raw-sample energy before update k; checkpoint after final update"
        ),
        "source_dependencies": source_dependencies,
    }
