"""Locked protocol and parent-artifact registry for the exact-MOD tests."""

from pathlib import Path


LATTICE_SIZE = 10
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 10
NUM_SPINS = LATTICE_SIZE * LATTICE_SIZE
NUM_BONDS = 2 * NUM_SPINS
CONNECTED_CONFIGURATIONS_PER_STEP = TRAIN_SAMPLES * NUM_BONDS

ARM_CONFIGS = {
    "moss_h70_mod": {
        "model": "moss_periodic_h70_exact_mod",
        "units": 70,
        "parameter_count": 60_344,
        "tensorflow_version": "2.17.1",
        "parent_last_10_energy_per_site": -0.6533686981201171,
        "parent_training_seconds": 43.56651473045349,
    },
    "option5_mod": {
        "model": "option05_wide_sine_exact_mod",
        "units": 128,
        "parameter_count": 57_828,
        "tensorflow_version": "2.21.0",
        "parent_last_10_energy_per_site": -0.5744965286254883,
        "parent_training_seconds": 93.33902939409018,
    },
    "best_bare_mod": {
        "model": "option05_best_bare_exact_mod",
        "units": 128,
        "parameter_count": 60_475,
        "tensorflow_version": "2.21.0",
        "parent_last_10_energy_per_site": -0.649488410949707,
        "parent_training_seconds": 145.41441846033558,
    },
}

BASELINE_ARTIFACTS = {
    "moss_h70": {
        "training": Path(
            "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/"
            "results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/"
            "training.csv"
        ),
        "result": Path(
            "TKAN/TKAN_NQS/MossSquareBaseline_L10_H70_S100_T200_Seed101_NoChunk/"
            "results/l10_h70_s100_t500_seed101_bare_no_marshall_20260825/"
            "result.json"
        ),
        "training_sha256": "ff618237868a66a3ed8722ad74edd7854a8f52f8dae0352dc7d0f6a4f4644275",
        "result_sha256": "18e977b3a4523ed9437478acb09eb116384d5f23187039c8e6ae32b30a5f7db5",
    },
    "option5": {
        "training": Path(
            "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/"
            "results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825/"
            "wide_sinekan/training.csv"
        ),
        "result": Path(
            "TKAN/TKAN_NQS/BSpline_vs_SineKAN_L10_H128_S100_T500_Seed101_NoChunk_20260825/"
            "results/bspline_vs_sinekan_l10_h128_s100_t500_seed101_no_chunk_20260825/"
            "wide_sinekan/result.json"
        ),
        "training_sha256": "63199380384f99e0a85e6e2da9bbc442f960ef539f40025ef8ca5d7b6d318049",
        "result_sha256": "ce5363cd5c96c09f3af51d21b1008aeee4b5b586050876fc2adaa8fe501fa7ff",
    },
    "best_bare": {
        "training": Path(
            "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/"
            "results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/"
            "training.csv"
        ),
        "result": Path(
            "TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/"
            "results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/"
            "result.json"
        ),
        "training_sha256": "d97117eb2ef70872a43e439980862cb86831a04a75bb7e5163607af0bbdde473",
        "result_sha256": "ddaec04c4b43e5782dbfb56a54f725ded7fd53c5dbee00477885dff531f9a29f",
    },
}


def experiment_protocol(arm_id, source_dependencies):
    config = ARM_CONFIGS[arm_id]
    return {
        "experiment": (
            "exact_mod_moss_h70_option05_best_bare_l10_s100_t500_"
            "seed101_20260901"
        ),
        "arm_id": arm_id,
        "model": config["model"],
        "source_model_modified": False,
        "isolated_change": {
            "location": "two-class autoregressive conditional probability map",
            "baseline": "softmax(r)",
            "variant": "r^2 / sum_k(r_k^2)",
            "trainable_parameters_added": 0,
            "denominator_epsilon": None,
            "probability_floor": None,
            "probability_clipping": False,
            "automatic_nan_repair": False,
            "softmax_mod_mixture": False,
            "unchanged": [
                "parent recurrent architecture and all state routing",
                "parent trainable parameter shapes and initial values",
                "complex phase path",
                "Hamiltonian and local-energy implementation",
                "Adam optimizer learning rate and gradient clipping",
                "sampling count step count seed and symmetry settings",
            ],
        },
        "paper_source": {
            "title": (
                "Entanglement and optimization within autoregressive neural "
                "quantum states"
            ),
            "doi": "10.1103/t2cg-kr7y",
            "equation": "Eq. (10)",
            "transfer_boundary": (
                "paper VMC evidence is preliminary, SR-based, initialization-"
                "dependent, and explicitly model-dependent"
            ),
        },
        "lattice_size": LATTICE_SIZE,
        "num_spins": NUM_SPINS,
        "num_bonds": NUM_BONDS,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg",
        "j1": 1.0,
        "j2": 0.0,
        "units": config["units"],
        "samples_per_step": TRAIN_SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": [-10.0, 10.0],
        "seed": SEED,
        "local_energy_batching": "all samples and all 200 bonds",
        "connected_configurations_per_step": CONNECTED_CONFIGURATIONS_PER_STEP,
        "chunking": False,
        "parameter_count": config["parameter_count"],
        "parent_last_10_energy_per_site": config[
            "parent_last_10_energy_per_site"
        ],
        "parent_training_seconds": config["parent_training_seconds"],
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "global_spin_flip_z2": False,
        "evaluation_performed": False,
        "primary_metric": "last_10_mean_energy_per_site",
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; row 500 is after 499 updates"
        ),
        "statistical_unit": "independent seeded training run",
        "independent_seed_count": 1,
        "source_dependencies": source_dependencies,
    }
