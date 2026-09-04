from model import OPTION_CONFIGS, option_config
from protocol import (
    BOND_CHUNK,
    ENERGY_SAMPLE_CHUNK,
    LATTICE_SIZE,
    LEARNING_RATE,
    OPTION_IDS,
    PRINT_EVERY,
    SEED,
    STEPS,
    TRAIN_SAMPLES,
    UNITS,
    experiment_protocol,
)


EXPECTED_OPTION_IDS = (
    "option_01_independent_init",
    "option_02_wide_spline",
    "option_03_sine_phase_head",
    "option_04_shallow_sine",
    "option_05_wide_sine",
    "option_06_hybrid",
    "option_07_deep_sine",
)


def test_locked_protocol_and_option_order():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TRAIN_SAMPLES == 100
    assert STEPS == 200
    assert LEARNING_RATE == 5e-4
    assert SEED == 101
    assert ENERGY_SAMPLE_CHUNK == 2
    assert BOND_CHUNK == 32
    assert PRINT_EVERY == 1
    assert OPTION_IDS == EXPECTED_OPTION_IDS


def test_seven_structural_configs_are_unique_and_h128():
    assert tuple(OPTION_CONFIGS) == tuple(range(1, 8))
    configs = [option_config(option_id) for option_id in OPTION_IDS]
    assert len({config["name"] for config in configs}) == 7
    assert all(config["units"] == 128 for config in configs)
    assert all(len(config["branch_specs"]) == 5 for config in configs)

    assert configs[0]["independent_projection_initializers"] is True
    assert (configs[1]["sub_kan_input_dim"], configs[1]["sub_kan_output_dim"]) == (4, 8)
    assert configs[2]["phase_head"] == "sine"
    assert {spec["kind"] for spec in configs[3]["branch_specs"]} == {"sine"}
    assert (configs[4]["sub_kan_input_dim"], configs[4]["sub_kan_output_dim"]) == (4, 8)
    assert [spec["kind"] for spec in configs[5]["branch_specs"]] == [
        "spline",
        "spline",
        "sine",
        "sine",
        "sine",
    ]
    assert {spec["kind"] for spec in configs[6]["branch_specs"]} == {"deep_sine"}


def test_protocol_record_is_exact_and_explicitly_has_no_evaluation():
    config = option_config(OPTION_IDS[0])
    record = experiment_protocol(OPTION_IDS[0], config, 52_438, {"source": "hash"})
    assert record["option_id"] == OPTION_IDS[0]
    assert record["option_number"] == 1
    assert record["structural_config"] == config
    assert record["lattice_size"] == 10
    assert record["num_spins"] == 100
    assert record["boundary_condition"] == "periodic"
    assert record["hamiltonian"] == "square_heisenberg"
    assert record["j1"] == 1.0
    assert record["j2"] == 0.0
    assert record["units"] == 128
    assert record["samples_per_step"] == 100
    assert record["steps"] == 200
    assert record["learning_rate"] == 5e-4
    assert record["optimizer"] == "Adam"
    assert record["seed"] == 101
    assert record["parameter_count"] == 52_438
    assert record["evaluation_performed"] is False
