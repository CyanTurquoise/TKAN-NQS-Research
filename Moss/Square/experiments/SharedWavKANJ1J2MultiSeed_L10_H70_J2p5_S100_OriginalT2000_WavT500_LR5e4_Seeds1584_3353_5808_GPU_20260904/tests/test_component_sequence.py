"""Contracts for the parameter-matched shared-WavKAN Moss sequence."""

import ast
import hashlib
import importlib.util
import itertools
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import pytest
import tensorflow as tf


PROJECT = Path(__file__).resolve().parents[1]
SQUARE_ROOT = PROJECT.parents[1]
PARENT_SEQUENCE = (
    PROJECT.parent
    / "SharedWavKANJ1J2Sequence_L10_H70_J2p5_S100_T500_LR5e4_Seed101_GPU_20260904"
)
ORIGINAL_SOURCE_FILES = (
    "energy.py",
    "interactions.py",
    "logger.py",
    "symmetries.py",
    "train.py",
    "utils.py",
)
EXPECTED_PARAMETER_COUNTS = {
    "original_moss_h70": 60_344,
    "wavkan_candidate_W": 60_484,
    "wavkan_update_Wg": 60_484,
    "wavkan_carry_Wmerge": 60_484,
}
REPLACEMENT_CONTRACT = {
    "original_moss_h70": (None, None, None),
    "wavkan_candidate_W": ("W", "W_wavkan", (70, 288)),
    "wavkan_update_Wg": ("Wg", "Wg_wavkan", (70, 288)),
    "wavkan_carry_Wmerge": ("Wmerge", "Wmerge_wavkan", (70, 280)),
}


def _load_file(module_name, path, short_modules=()):
    """Load one source file under a unique name without leaking short imports."""
    source_directory = str(path.parent)
    displaced = {name: sys.modules.pop(name, None) for name in short_modules}
    sys.path.insert(0, source_directory)
    try:
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(source_directory)
        for name in short_modules:
            sys.modules.pop(name, None)
            if displaced[name] is not None:
                sys.modules[name] = displaced[name]


PROTOCOL = _load_file(
    "_wavkan_component_sequence_protocol",
    PROJECT / "protocol.py",
)
ARMS = tuple(PROTOCOL.ARMS)
J1J2 = _load_file(
    "_shared_wavkan_j1j2_energy",
    PROJECT / "j1j2_energy.py",
)


@pytest.fixture(scope="session")
def arm_modules():
    modules = {}
    for arm in ARMS:
        source = PROJECT / PROTOCOL.ARM_CONFIGS[arm]["source_directory"]
        modules[arm] = _load_file(
            f"_wavkan_component_sequence_{arm}_RNN",
            source / "RNN.py",
            short_modules=("RNN", "symmetries", "wavkan"),
        )
    return modules


def _build_model(module, seed=1584):
    model = module.periodic_cMDRNNWavefunction(
        systemsize_x=2,
        systemsize_y=2,
        units=70,
        local_hilbert_space=2,
        cell=module.MDPeriodic,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
        tf_dtype=tf.float32,
    )
    model.log_probsamps(
        tf.constant([[0.0, 1.0, 1.0, 0.0]], tf.float32),
        symmetrize=False,
        parity=False,
    )
    return model


def _model_variables(model):
    return (
        list(model.rnn.trainable_variables)
        + list(model.dense.trainable_variables)
        + list(model.dense_phase.trainable_variables)
    )


def _parameter_count(model):
    return sum(int(np.prod(variable.shape)) for variable in _model_variables(model))


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _leaf_variable_name(variable):
    return variable.name.rsplit("/", 1)[-1].split(":", 1)[0]


def _wavkan_layer(model, attribute):
    layer = getattr(model.rnn, attribute)
    assert type(layer).__name__ == "MorletWavKAN"
    return layer


def _call_name(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def test_arm_modules_have_unique_names_and_class_objects(arm_modules):
    assert set(arm_modules) == set(ARMS)
    assert len({module.__name__ for module in arm_modules.values()}) == len(ARMS)
    assert len({id(module.MDPeriodic) for module in arm_modules.values()}) == len(ARMS)
    assert all(sys.modules[module.__name__] is module for module in arm_modules.values())
    assert "RNN" not in {module.__name__ for module in arm_modules.values()}


def test_original_non_rnn_sources_are_byte_identical_for_every_arm():
    for arm in ARMS:
        source = PROJECT / PROTOCOL.ARM_CONFIGS[arm]["source_directory"]
        for filename in ORIGINAL_SOURCE_FILES:
            assert _sha256(source / filename) == _sha256(SQUARE_ROOT / filename)
    original_source = PROJECT / PROTOCOL.ARM_CONFIGS["original_moss_h70"][
        "source_directory"
    ]
    assert _sha256(original_source / "RNN.py") == _sha256(SQUARE_ROOT / "RNN.py")


def test_every_model_source_is_byte_identical_to_parent_shared_sequence():
    for arm in ARMS:
        source = PROJECT / PROTOCOL.ARM_CONFIGS[arm]["source_directory"]
        parent_source = PARENT_SEQUENCE / PROTOCOL.ARM_CONFIGS[arm]["source_directory"]
        filenames = list(ORIGINAL_SOURCE_FILES) + ["RNN.py"]
        if PROTOCOL.ARM_CONFIGS[arm]["replacement"] is not None:
            filenames.append("wavkan.py")
        for filename in filenames:
            assert _sha256(source / filename) == _sha256(parent_source / filename)


def test_locked_common_seed_set_and_requested_step_budgets():
    assert PROTOCOL.SEEDS == (1584, 3353, 5808)
    assert len(set(PROTOCOL.SEEDS)) == 3
    assert 101 not in PROTOCOL.SEEDS
    assert PROTOCOL.steps_for_arm("original_moss_h70") == 2000
    assert all(PROTOCOL.steps_for_arm(arm) == 500 for arm in ARMS[1:])
    assert PROTOCOL.WAVELET_INITIALIZER_OFFSET == 3000

    selection = __import__("json").loads((PROJECT / "seed-selection.json").read_text())
    assert tuple(selection["seeds"]) == PROTOCOL.SEEDS
    assert selection["same_seed_used_for_all_models"] is True


@pytest.mark.parametrize("arm", ARMS)
def test_exactly_the_declared_kernel_is_replaced_and_counts_match(arm_modules, arm):
    model = _build_model(arm_modules[arm])
    replaced, wavkan_attribute, expected_wavelet_shape = REPLACEMENT_CONTRACT[arm]
    direct_kernels = {name for name in ("W", "Wg", "Wmerge") if hasattr(model.rnn, name)}
    expected_direct = {"W", "Wg", "Wmerge"} - ({replaced} if replaced else set())
    assert direct_kernels == expected_direct
    assert hasattr(model.rnn, "b")
    assert hasattr(model.rnn, "bg")
    assert model.rnn.b.shape == (70,)
    assert model.rnn.bg.shape == (70,)
    assert _parameter_count(model) == EXPECTED_PARAMETER_COUNTS[arm]
    assert len(model.rnn.non_trainable_variables) == 0

    wavkan_attributes = [
        name
        for name in ("W_wavkan", "Wg_wavkan", "Wmerge_wavkan")
        if hasattr(model.rnn, name)
    ]
    if wavkan_attribute is None:
        assert wavkan_attributes == []
        return

    assert wavkan_attributes == [wavkan_attribute]
    layer = _wavkan_layer(model, wavkan_attribute)
    assert [_leaf_variable_name(variable) for variable in layer.trainable_variables] == [
        "scale",
        "translation",
        "wavelet_weights",
    ]
    assert tuple(layer.scale.shape) == (70, 1)
    assert tuple(layer.translation.shape) == (70, 1)
    assert tuple(layer.wavelet_weights.shape) == expected_wavelet_shape
    assert not hasattr(layer, "bias")
    assert len(layer.non_trainable_variables) == 0
    tracked_ids = {id(variable) for variable in model.rnn.trainable_variables}
    assert all(id(variable) in tracked_ids for variable in layer.trainable_variables)


def test_all_arms_use_the_same_shared_wavkan_source():
    paths = [
        PROJECT / PROTOCOL.ARM_CONFIGS[arm]["source_directory"] / "wavkan.py"
        for arm in ARMS
        if PROTOCOL.ARM_CONFIGS[arm]["replacement"] is not None
    ]
    assert len({_sha256(path) for path in paths}) == 1
    source = paths[0].read_text()
    tree = ast.parse(source)
    calls = {
        _call_name(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    forbidden_calls = {
        "tf.clip_by_value",
        "tf.math.is_finite",
        "tf.where",
        "tf.maximum",
        "tf.minimum",
        "tf.keras.layers.BatchNormalization",
        "tf.map_fn",
        "tf.vectorized_map",
        "np.nan_to_num",
    }
    assert calls.isdisjoint(forbidden_calls)
    assert not any(isinstance(node, (ast.Try, ast.For, ast.While)) for node in ast.walk(tree))
    assert "epsilon" not in source.lower()
    assert "log_scale" not in source
    assert "chunk" not in source.lower()
    assert "shared_parameter_shape = (self.units, 1)" in source


def test_all_shared_arms_have_the_same_near_moss_parameter_count():
    shared_counts = [EXPECTED_PARAMETER_COUNTS[arm] for arm in ARMS[1:]]
    assert shared_counts == [60_484, 60_484, 60_484]
    assert shared_counts[0] - EXPECTED_PARAMETER_COUNTS[ARMS[0]] == 140


@pytest.mark.parametrize(
    "arm",
    ("wavkan_candidate_W", "wavkan_update_Wg", "wavkan_carry_Wmerge"),
)
def test_morlet_layer_matches_the_declared_formula(arm_modules, arm):
    layer_class = arm_modules[arm].MorletWavKAN
    layer = layer_class(units=2, name=f"formula_{arm}", dtype=tf.float32)
    inputs = tf.constant([[0.25, -0.5], [1.0, 0.75]], tf.float32)
    layer(inputs)
    scale = np.asarray([[1.0], [0.5]], np.float32)
    translation = np.asarray([[0.25], [-0.25]], np.float32)
    weights = np.asarray([[0.2, -0.4], [0.6, 0.1]], np.float32)
    layer.scale.assign(scale)
    layer.translation.assign(translation)
    layer.wavelet_weights.assign(weights)

    actual = layer(inputs).numpy()
    standardized = (
        inputs.numpy()[:, None, :] - translation[None, :, :]
    ) / scale[None, :, :]
    expected = np.sum(
        np.cos(5.0 * standardized)
        * np.exp(-0.5 * standardized**2)
        * weights[None, :, :],
        axis=2,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "arm",
    ("wavkan_candidate_W", "wavkan_update_Wg", "wavkan_carry_Wmerge"),
)
def test_wavkan_initial_scale_translation_and_weight_bound(arm_modules, arm):
    model = _build_model(arm_modules[arm])
    _, attribute, amplitude_shape = REPLACEMENT_CONTRACT[arm]
    layer = _wavkan_layer(model, attribute)
    np.testing.assert_array_equal(layer.scale.numpy(), np.ones((70, 1), np.float32))
    np.testing.assert_array_equal(
        layer.translation.numpy(), np.zeros((70, 1), np.float32)
    )
    assert tuple(layer.wavelet_weights.shape) == amplitude_shape
    bound = 1.0 / np.sqrt(amplitude_shape[1])
    assert np.all(np.isfinite(layer.wavelet_weights.numpy()))
    assert np.max(np.abs(layer.wavelet_weights.numpy())) <= bound


@pytest.mark.parametrize("arm", ARMS)
def test_cell_sampling_scoring_normalization_and_batch_independence(arm_modules, arm):
    module = arm_modules[arm]
    model = _build_model(module)
    cell_inputs = tuple(
        tf.constant([[0.2 + 0.1 * index, -0.4 + 0.05 * index]] * 3, tf.float32)
        for index in range(4)
    )
    cell_states = tuple(
        tf.reshape(
            tf.linspace(-0.8 + 0.1 * index, 0.9 + 0.1 * index, 3 * 70),
            (3, 70),
        )
        for index in range(4)
    )
    output, state = model.rnn(cell_inputs, cell_states)
    assert output.shape == (3, 70)
    assert state.shape == (3, 70)
    np.testing.assert_allclose(output, state, rtol=0.0, atol=0.0)
    assert bool(tf.reduce_all(tf.math.is_finite(output)))

    samples = model.sample(16)
    log_probabilities, log_amplitudes = model.log_probsamps(
        samples, symmetrize=False, parity=False
    )
    assert samples.shape == (16, 4)
    assert set(np.unique(samples.numpy())).issubset({0.0, 1.0})
    assert log_probabilities.shape == (16,)
    assert log_amplitudes.shape == (16,)
    assert log_probabilities.dtype == tf.float32
    assert log_amplitudes.dtype == tf.complex64
    assert bool(tf.reduce_all(tf.math.is_finite(log_probabilities)))
    assert bool(tf.reduce_all(tf.math.is_finite(tf.math.real(log_amplitudes))))
    assert bool(tf.reduce_all(tf.math.is_finite(tf.math.imag(log_amplitudes))))
    np.testing.assert_allclose(
        tf.math.real(log_amplitudes), 0.5 * log_probabilities, rtol=0.0, atol=0.0
    )

    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)), tf.float32
    )
    all_log_probabilities, _ = model.log_probsamps(
        configurations, symmetrize=False, parity=False
    )
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(all_log_probabilities)), 1.0, rtol=1e-6, atol=1e-6
    )

    first = configurations[5:6]
    paired = tf.concat((first, configurations[10:11]), axis=0)
    alone_log_probability, alone_log_amplitude = model.log_probsamps(
        first, symmetrize=False, parity=False
    )
    paired_log_probability, paired_log_amplitude = model.log_probsamps(
        paired, symmetrize=False, parity=False
    )
    np.testing.assert_allclose(
        alone_log_probability[0], paired_log_probability[0], rtol=0.0, atol=1e-6
    )
    np.testing.assert_allclose(
        alone_log_amplitude[0], paired_log_amplitude[0], rtol=0.0, atol=5e-6
    )


@pytest.mark.parametrize("arm", ARMS)
def test_every_active_cell_variable_has_a_finite_nonzero_gradient(arm_modules, arm):
    model = _build_model(arm_modules[arm])
    cell_inputs = tuple(
        tf.constant(
            [
                [0.15 + 0.08 * index, -0.75 + 0.04 * index],
                [0.65 - 0.03 * index, 0.35 + 0.07 * index],
            ],
            tf.float32,
        )
        for index in range(4)
    )
    cell_states = tuple(
        tf.reshape(
            tf.linspace(-0.9 + 0.07 * index, 1.1 + 0.05 * index, 2 * 70),
            (2, 70),
        )
        for index in range(4)
    )
    weights = tf.reshape(tf.linspace(0.25, 1.75, 2 * 70), (2, 70))
    with tf.GradientTape() as tape:
        output, _ = model.rnn(cell_inputs, cell_states)
        loss = tf.reduce_sum(output * weights)
    gradients = tape.gradient(loss, model.rnn.trainable_variables)
    assert all(gradient is not None for gradient in gradients)
    assert all(bool(tf.reduce_all(tf.math.is_finite(gradient))) for gradient in gradients)
    assert all(float(tf.linalg.global_norm([gradient])) > 0.0 for gradient in gradients)


@pytest.mark.parametrize("arm", ARMS)
def test_checkpoint_round_trip_restores_every_model_tensor(tmp_path, arm_modules, arm):
    module = arm_modules[arm]
    model = _build_model(module, seed=PROTOCOL.SEEDS[0])
    variables = _model_variables(model)
    for index, variable in enumerate(variables):
        variable.assign(tf.fill(variable.shape, tf.cast((index + 1) / 1000.0, variable.dtype)))
    expected = [variable.numpy().copy() for variable in variables]
    checkpoint = tf.train.Checkpoint(
        rnn=model.rnn, dense=model.dense, dense_phase=model.dense_phase
    )
    arm_checkpoint_directory = tmp_path / arm
    arm_checkpoint_directory.mkdir()
    checkpoint_path = checkpoint.save(str(arm_checkpoint_directory / "model"))

    restored_model = _build_model(module, seed=999)
    restored_checkpoint = tf.train.Checkpoint(
        rnn=restored_model.rnn,
        dense=restored_model.dense,
        dense_phase=restored_model.dense_phase,
    )
    status = restored_checkpoint.restore(checkpoint_path)
    status.assert_consumed()
    actual = [variable.numpy() for variable in _model_variables(restored_model)]
    assert len(actual) == len(expected)
    for expected_array, actual_array in zip(expected, actual):
        np.testing.assert_array_equal(actual_array, expected_array)


def _load_initialization_module():
    displaced = sys.modules.pop("protocol", None)
    sys.modules["protocol"] = PROTOCOL
    try:
        return _load_file(
            "_wavkan_component_sequence_initialization",
            PROJECT / "initialization.py",
        )
    finally:
        sys.modules.pop("protocol", None)
        if displaced is not None:
            sys.modules["protocol"] = displaced


def test_seed_specific_snapshots_restore_retained_tensors_and_pair_wavkan(
    arm_modules,
):
    initialization = _load_initialization_module()
    records_by_seed = {}
    snapshot_hashes = set()
    wavelet_hashes = set()
    for seed in PROTOCOL.SEEDS:
        selected_snapshot = initialization.snapshot_path(seed)
        selected_manifest = initialization.manifest_path(seed)
        assert selected_snapshot.is_file()
        assert selected_manifest.is_file()
        records = {}
        with np.load(selected_snapshot) as snapshot:
            snapshot_hashes.add(initialization.file_sha256(selected_snapshot))
            for arm in ARMS:
                model = _build_model(arm_modules[arm], seed=999)
                assigned = initialization.assign_paired_initialization(
                    model, arm, seed, selected_snapshot
                )
                record = initialization.initialization_record(
                    model, arm, seed, selected_snapshot
                )
                assert assigned == record
                assert record["arm"] == arm
                assert record["seed"] == seed
                records[arm] = record
                for logical_key in initialization.RETAINED_KEYS_BY_ARM[arm]:
                    assert logical_key in snapshot.files
                    assert record["retained_tensor_sha256"][logical_key] == (
                        initialization.array_sha256(snapshot[logical_key])
                    )

        assert records["wavkan_candidate_W"]["wavkan_tensor_sha256"] == records[
            "wavkan_update_Wg"
        ]["wavkan_tensor_sha256"]
        for name in ("scale", "translation"):
            shared_hashes = {
                records[arm]["wavkan_tensor_sha256"][name] for arm in ARMS[1:]
            }
            assert len(shared_hashes) == 1
        wavelet_hashes.add(
            records["wavkan_candidate_W"]["wavkan_tensor_sha256"][
                "wavelet_weights"
            ]
        )
        records_by_seed[seed] = records

    assert len(snapshot_hashes) == len(PROTOCOL.SEEDS)
    assert len(wavelet_hashes) == len(PROTOCOL.SEEDS)


def _binary_states(num_spins):
    indices = np.arange(2**num_spins, dtype=np.int64)
    shifts = np.arange(num_spins - 1, -1, -1, dtype=np.int64)
    return ((indices[:, None] >> shifts[None, :]) & 1).astype(np.float32)


def _state_index(state):
    powers = 2 ** np.arange(len(state) - 1, -1, -1, dtype=np.int64)
    return int(np.dot(state.astype(np.int64), powers))


def _explicit_j1j2_local_row(state, psi, bonds, weights):
    spins = 2.0 * state - 1.0
    index = _state_index(state)
    action = 0.0j
    for (first, second), weight in zip(bonds, weights):
        action += 0.25 * weight * spins[first] * spins[second] * psi[index]
        if spins[first] != spins[second]:
            flipped = state.copy()
            flipped[first] = 1.0 - flipped[first]
            flipped[second] = 1.0 - flipped[second]
            action += 0.5 * weight * psi[_state_index(flipped)]
    return action / psi[index]


class _TableWavefunction:
    def __init__(self, log_amplitudes):
        self.log_amplitudes = tf.constant(log_amplitudes, tf.complex64)

    def log_probsamps(self, samples, symmetrize=False, parity=False):
        assert not symmetrize
        assert not parity
        powers = tf.constant(
            2 ** np.arange(int(samples.shape[1]) - 1, -1, -1, dtype=np.int64)
        )
        indices = tf.reduce_sum(
            tf.cast(samples, tf.int64) * powers[tf.newaxis, :], axis=1
        )
        values = tf.gather(self.log_amplitudes, indices)
        return 2.0 * tf.math.real(values), values


def test_periodic_j1j2_bonds_and_classical_reference():
    for lattice_size in (3, 10):
        j1_bonds = J1J2.periodic_square_j1_bonds(lattice_size)
        j2_bonds = J1J2.periodic_square_j2_bonds(lattice_size)
        assert len(j1_bonds) == 2 * lattice_size**2
        assert len(j2_bonds) == 2 * lattice_size**2
        assert len({tuple(sorted(bond)) for bond in j1_bonds}) == len(j1_bonds)
        assert len({tuple(sorted(bond)) for bond in j2_bonds}) == len(j2_bonds)

    lattice_size = 10
    j1_bonds = J1J2.periodic_square_j1_bonds(lattice_size)
    j2_bonds = J1J2.periodic_square_j2_bonds(lattice_size)
    neel = np.asarray(
        [(x + y) % 2 for y in range(lattice_size) for x in range(lattice_size)],
        np.float32,
    )
    stripe = np.asarray(
        [x % 2 for y in range(lattice_size) for x in range(lattice_size)],
        np.float32,
    )
    for state in (neel, stripe):
        spins = 2.0 * state - 1.0
        diagonal = 0.25 * sum(
            spins[first] * spins[second] for first, second in j1_bonds
        )
        diagonal += 0.25 * 0.5 * sum(
            spins[first] * spins[second] for first, second in j2_bonds
        )
        assert diagonal / (lattice_size**2) == pytest.approx(-0.25)


def test_j1j2_local_energy_matches_explicit_l3_rows():
    lattice_size = 3
    states = _binary_states(lattice_size**2)
    indices = np.arange(len(states), dtype=np.float32)
    log_amplitudes = 0.001 * indices + 1j * 0.017 * indices
    table = _TableWavefunction(log_amplitudes.astype(np.complex64))
    local_energy = J1J2.get_J1J2_Energy_Vectorized_square(
        lattice_size,
        table.log_probsamps,
        j1=1.0,
        j2=0.5,
    )
    selected_indices = np.asarray([0, 1, 7, 42, 127, 256, 510, 511])
    selected_states = tf.constant(states[selected_indices], tf.float32)
    selected_logs = tf.gather(table.log_amplitudes, selected_indices)
    actual = local_energy(selected_states, selected_logs).numpy()
    bonds = J1J2.periodic_square_j1_bonds(lattice_size)
    bonds += J1J2.periodic_square_j2_bonds(lattice_size)
    weights = [1.0] * (2 * lattice_size**2)
    weights += [0.5] * (2 * lattice_size**2)
    psi = np.exp(log_amplitudes)
    expected = np.asarray(
        [
            _explicit_j1j2_local_row(states[index], psi, bonds, weights)
            for index in selected_indices
        ]
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


def test_j1j2_source_and_runner_have_no_chunk_or_fallback_path():
    source = (PROJECT / "j1j2_energy.py").read_text()
    tree = ast.parse(source)
    calls = {
        _call_name(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    assert "tf.while_loop" not in calls
    assert "tf.map_fn" not in calls
    assert not any(isinstance(node, (ast.Try, ast.While)) for node in ast.walk(tree))
    runner = (PROJECT / "run_experiment.py").read_text()
    assert "get_legacy_train_compatible_J1J2_energy" in runner
    assert '"chunk_size": None' in runner


@pytest.mark.parametrize("arm", ARMS)
def test_one_finite_j1j2_vmc_update_per_arm(arm_modules, arm):
    module = arm_modules[arm]
    model = module.periodic_cMDRNNWavefunction(
        systemsize_x=3,
        systemsize_y=3,
        units=70,
        local_hilbert_space=2,
        cell=module.MDPeriodic,
        use_complex=True,
        h_symmetries=False,
        seed=PROTOCOL.SEEDS[0],
        tf_dtype=tf.float32,
    )
    samples = model.sample(4)
    local_energy = J1J2.get_J1J2_Energy_Vectorized_square(
        3, model.log_probsamps, j1=1.0, j2=0.5
    )
    variables = _model_variables(model)
    with tf.GradientTape() as tape:
        _, log_amplitudes = model.log_probsamps(samples, False, False)
        energies = tf.stop_gradient(local_energy(samples, log_amplitudes))
        loss = 2.0 * tf.math.real(
            tf.reduce_mean(tf.math.conj(log_amplitudes) * energies)
            - tf.reduce_mean(tf.math.conj(log_amplitudes)) * tf.reduce_mean(energies)
        )
    gradients = tape.gradient(loss, variables)
    assert bool(tf.math.is_finite(loss))
    assert all(gradient is not None for gradient in gradients)
    assert all(bool(tf.reduce_all(tf.math.is_finite(gradient))) for gradient in gradients)
    clipped = [tf.clip_by_value(gradient, -10.0, 10.0) for gradient in gradients]
    tf.keras.optimizers.Adam(5e-4).apply_gradients(zip(clipped, variables))
