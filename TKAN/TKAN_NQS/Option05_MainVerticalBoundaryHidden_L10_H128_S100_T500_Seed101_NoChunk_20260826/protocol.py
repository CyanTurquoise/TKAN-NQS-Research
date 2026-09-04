"""Locked protocol for the main vertical-boundary hidden path."""

import importlib.util
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
PARENT = (
    PROJECT.parent
    / "Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826"
)
SPEC = importlib.util.spec_from_file_location(
    "boundary_hidden_parent_protocol", PARENT / "protocol.py"
)
PARENT_PROTOCOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PARENT_PROTOCOL)

LATTICE_SIZE = 10
UNITS = 128
TRAIN_SAMPLES = 100
STEPS = 500
LEARNING_RATE = 5e-4
SEED = 101
PRINT_EVERY = 10
EXPECTED_PARAMETER_COUNT = 60_476
EXPERIMENT = (
    "option05_main_vertical_boundary_hidden_l10_h128_s100_t500_seed101_"
    "no_chunk_20260826"
)
PREVIOUS_WINNER_LAST_10_ENERGY_PER_SITE = -0.649075668334961
MOSS_LAST_10_ENERGY_PER_SITE = -0.6533686981201171
EXPECTED_SOURCE_HASHES = dict(PARENT_PROTOCOL.EXPECTED_SOURCE_HASHES)
EXPECTED_SOURCE_HASHES.update(
    {
        "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/init_models.py": "49a53b97840a3e9de6979f0d8d3dee60e30b8941f3ab9df1bf11104deb10c420",
        "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/protocol.py": "f083c7cbc190d3bad48a185f11f5a1255316d7e2b5924aacf7cca5be89053d0a",
        "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/run_arm.py": "546c0e2761adc3baef02ea708d9964ad8576ccc7cdf5c1dacf2e659d5878ede1",
        "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_probability_head_init_fine_l10_h128_s100_t500_seed101_no_chunk_20260826/twelve_hundredths_probability_head/training.csv": "8ffa85e7a12a20f3d6f2c75616ac4cd5131e21c1357c77eb6356bda753b4260a",
        "TKAN/TKAN_NQS/Option05_ProbabilityHeadInitFine_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_probability_head_init_fine_l10_h128_s100_t500_seed101_no_chunk_20260826/twelve_hundredths_probability_head/result.json": "cafdba15739d130ecf2d78519ca69343a1c3ccf5ae90b3018a203e15f17b3d07",
    }
)


def experiment_protocol(arm_id, source_dependencies):
    if arm_id != "main_vertical_boundary_hidden":
        raise KeyError(arm_id)
    return {
        "experiment": EXPERIMENT,
        "arm_id": arm_id,
        "model": "option05_best_periodic_main_vertical_boundary_hidden",
        "source_model_modified": False,
        "isolated_change": {
            "location": "packed main-gate recurrent preactivation",
            "equation": (
                "main_hidden = mixed_hidden + delta * first_row_hidden "
                "on the final row"
            ),
            "new_scale_shape": [],
            "new_scale_initializer": "zeros",
            "trainable_parameters_added": 1,
            "unchanged": [
                "causal traversal and cached boundary value",
                "all KAN branch inputs and equations",
                "candidate and cell-write routes",
                "probability and phase heads",
                "sampler, Hamiltonian, optimizer, and VMC estimator",
            ],
            "literature_boundary": (
                "multidimensional RNNs motivate directional hidden paths; "
                "the tied scalar transfer is a new TKAN ablation"
            ),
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
        "chunking": False,
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "moss_parameter_count": 60_344,
        "parameter_difference_vs_moss": 132,
        "use_complex": True,
        "apply_marshall_sign": False,
        "h_symmetries_u1": False,
        "l_symmetries_c4v": False,
        "spin_parity": False,
        "global_spin_flip_z2": False,
        "evaluation_performed": False,
        "primary_metric": "last_10_mean_energy_per_site",
        "advance_gate": {
            "beat_previous_winner": PREVIOUS_WINNER_LAST_10_ENERGY_PER_SITE,
            "complete_stage1_beat_moss": MOSS_LAST_10_ENERGY_PER_SITE,
            "direction": "lower_is_better",
        },
        "energy_row_semantics": (
            "row k is sampled before optimizer update k; row 500 is after 499 updates"
        ),
        "source_dependencies": source_dependencies,
    }
