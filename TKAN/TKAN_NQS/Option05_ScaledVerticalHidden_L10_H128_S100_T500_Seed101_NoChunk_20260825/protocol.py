"""Locked protocol for learned diagonal scaling of the vertical hidden path."""


LATTICE_SIZE = 10
UNITS = 128
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 10
EXPECTED_PARAMETER_COUNT = 57_956
EXPERIMENT = "option05_scaled_vertical_hidden_l10_h128_s100_t500_seed101_no_chunk_20260825"
PARENT_LAST_10_ENERGY_PER_SITE = -0.5744965286254883
FIXED_VERTICAL_LAST_10_ENERGY_PER_SITE = -0.5831302528381348
MOSS_LAST_10_ENERGY_PER_SITE = -0.6533686981201171

EXPECTED_SOURCE_HASHES = {
    "TKAN/2502.17144v3.pdf": "e3e68ab0eed9e97bd69b71340e4b5e806306fe9e07abf603beb2b223d3e2c55e",
    "Moss/Square/RNN.py": "e0c9d9948808dca5db7265d387ec1836a01c937ff1bbad76f38fc9bdf51ae65f",
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py": "62718326d926b8a4d0ac18d10d23f82313e4f7534ba7e8eacbbc1e6479d2c1e8",
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/experimental_tkan.py": "1493c6d06c0fca75d5f54ce052468661591540fb5263b6fe540f048bc2cf949c",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": "9d0ec0574343009f7d5b2b611c3260cebdf102ea903fe7dcfb174fa9aa9c560c",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": "8f132462fab4807f8d89840e9bcc0d6cc229d94492f6575ce7b96a549e9ad169",
    "TKAN/TKAN_NQS/Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_vertical_hidden_l10_h128_s100_t500_seed101_no_chunk_20260825/training.csv": "fb43caeed8fa4f9934d25d65ec334a7ad940af16018ba5adbe529f2865051ecd",
    "TKAN/TKAN_NQS/Option05_VerticalHidden_L10_H128_S100_T500_Seed101_NoChunk_20260825/results/option05_vertical_hidden_l10_h128_s100_t500_seed101_no_chunk_20260825/result.json": "076cfc5b02574d968d311da3429201ed2979c5c6db2921e11f12d65bdd3be0d4",
}


def experiment_protocol(source_dependencies):
    return {
        "experiment": EXPERIMENT,
        "model": "option_05_wide_sine_scaled_vertical_hidden",
        "source_model_modified": False,
        "isolated_change": {
            "parent": "fixed unit vertical-hidden shortcut",
            "variant": "trainable per-hidden-feature vertical scale",
            "initial_scale": 1.0,
            "scale_shape": [UNITS],
            "trainable_parameters_added": UNITS,
            "unchanged": [
                "vertical frontier and scan",
                "cell and candidate equations",
                "cell and branch states",
                "SineKAN branches and output gate",
                "probability and phase heads",
            ],
        },
        "lattice_size": LATTICE_SIZE,
        "num_spins": 100,
        "num_bonds": 200,
        "boundary_condition": "periodic",
        "hamiltonian": "square_nearest_neighbour_af_heisenberg",
        "j1": 1.0,
        "j2": 0.0,
        "units": UNITS,
        "samples_per_step": TRAIN_SAMPLES,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_schedule": "constant",
        "optimizer": "Adam",
        "gradient_clip": [-10.0, 10.0],
        "seed": SEED,
        "local_energy_batching": "all_samples_all_bonds",
        "connected_configurations_per_step": 20_000,
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "evaluation_performed": False,
        "primary_metric": "last_10_mean_energy_per_site",
        "advance_gate": {
            "beat_parent": PARENT_LAST_10_ENERGY_PER_SITE,
            "beat_fixed_vertical": FIXED_VERTICAL_LAST_10_ENERGY_PER_SITE,
            "complete_stage1_beat_moss": MOSS_LAST_10_ENERGY_PER_SITE,
            "direction": "lower_is_better",
        },
        "source_dependencies": source_dependencies,
    }
