"""Locked protocol for a rank-4 direction-specific vertical gate map."""


LATTICE_SIZE = 10
UNITS = 128
VERTICAL_RANK = 4
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 10
EXPECTED_PARAMETER_COUNT = 59_876
EXPERIMENT = "option05_lowrank_vertical_gates_l10_h128_s100_t500_seed101_no_chunk_20260825"
PARENT_LAST_10 = -0.5744965286254883
FIXED_VERTICAL_LAST_10 = -0.5831302528381348
MOSS_LAST_10 = -0.6533686981201171

EXPECTED_SOURCE_HASHES = {
    "TKAN/2502.17144v3.pdf": "e3e68ab0eed9e97bd69b71340e4b5e806306fe9e07abf603beb2b223d3e2c55e",
    "Moss/Square/RNN.py": "e0c9d9948808dca5db7265d387ec1836a01c937ff1bbad76f38fc9bdf51ae65f",
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py": "62718326d926b8a4d0ac18d10d23f82313e4f7534ba7e8eacbbc1e6479d2c1e8",
    "TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/experimental_tkan.py": "1493c6d06c0fca75d5f54ce052468661591540fb5263b6fe540f048bc2cf949c",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/physics.py": "9d0ec0574343009f7d5b2b611c3260cebdf102ea903fe7dcfb174fa9aa9c560c",
    "TKAN/TKAN_NQS/Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822/train.py": "8f132462fab4807f8d89840e9bcc0d6cc229d94492f6575ce7b96a549e9ad169",
}


def experiment_protocol(source_dependencies):
    return {
        "experiment": EXPERIMENT,
        "model": "option_05_wide_sine_rank4_vertical_gates",
        "source_model_modified": False,
        "isolated_change": {
            "baseline_main_gates": "xW + h_chain U + b",
            "variant_main_gates": "xW + h_chain U + (h_up A) B + b",
            "vertical_rank": VERTICAL_RANK,
            "vertical_left_shape": [UNITS, VERTICAL_RANK],
            "vertical_right_shape": [VERTICAL_RANK, 3 * UNITS],
            "trainable_parameters_added": 4 * VERTICAL_RANK * UNITS,
            "unchanged": [
                "sigmoid candidate and cell equations",
                "chain cell and branch states",
                "five SineKAN branches and output gate",
                "probability and phase heads",
                "causal vertical frontier and snake scan",
            ],
        },
        "lattice_size": 10,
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
            "beat_parent": PARENT_LAST_10,
            "beat_fixed_vertical": FIXED_VERTICAL_LAST_10,
            "complete_stage1_beat_moss": MOSS_LAST_10,
            "direction": "lower_is_better",
        },
        "source_dependencies": source_dependencies,
    }
