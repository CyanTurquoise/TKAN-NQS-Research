import hashlib
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import tensorflow as tf

from model import SnakeTKANNQS
from physics import (
    HeisenbergHamiltonian,
    J1J2Hamiltonian,
    periodic_square_j1_bonds,
    periodic_square_j2_bonds,
)
from protocol import (
    BOND_CHUNK,
    ENERGY_SAMPLE_CHUNK,
    EVALUATION_CHUNK,
    EVALUATION_SAMPLES,
    J2,
    LATTICE_SIZE,
    LEARNING_RATE,
    TEST_STEPS,
    TRAIN_SAMPLES,
    UNITS,
)
from train import make_train_step


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parents[2]


def all_binary_configurations(num_spins):
    return tf.constant(list(itertools.product((0.0, 1.0), repeat=num_spins)), tf.float32)


def test_requested_l10_protocol_constants():
    assert LATTICE_SIZE == 10
    assert UNITS == 128
    assert TEST_STEPS == 10
    assert TRAIN_SAMPLES == 100
    assert ENERGY_SAMPLE_CHUNK == 2
    assert BOND_CHUNK == 32
    assert LEARNING_RATE == 5e-5
    assert EVALUATION_SAMPLES == 10_000
    assert EVALUATION_CHUNK == 20
    assert J2 == 0.5


def test_snake_order_uses_x_major_storage():
    model = SnakeTKANNQS(3, units=4, seed=3)
    assert model.scan_indices.numpy().tolist() == [0, 3, 6, 7, 4, 1, 2, 5, 8]
    assert model.inverse_scan_indices.numpy().tolist() == [0, 5, 6, 1, 4, 7, 2, 3, 8]


def test_h128_parameter_count_and_state_shapes():
    model = SnakeTKANNQS(2, units=128, seed=5)
    assert model.parameter_count == 51_250
    states = model._zero_states(3)
    output, new_states = model.cell(tf.zeros((3, 2)), states, training=False)
    assert output.shape == (3, 128)
    assert [tuple(state.shape) for state in new_states] == [(3, 128), (3, 128), (3, 2)]


def test_model_has_no_external_bias_or_symmetry_components():
    model = SnakeTKANNQS(2, units=4, seed=7)
    assert not hasattr(model, "adapter")
    assert not hasattr(model, "arm")
    assert not hasattr(model, "feature_mask")
    assert not hasattr(model, "coupling_adapter")
    names = [variable.path.lower() for variable in model.trainable_variables]
    forbidden = ("adapter", "marshall", "symmetry", "parity", "coupling", "physics")
    assert all(all(word not in name for word in forbidden) for name in names)


def test_sample_and_wavefunction_contract_without_u1_constraint():
    model = SnakeTKANNQS(2, units=4, seed=11)
    samples = model.sample(64)
    log_probabilities, log_amplitudes = model.log_probsamps(samples)
    assert samples.shape == (64, 4)
    assert samples.dtype == tf.float32
    assert set(np.unique(samples.numpy())).issubset({0.0, 1.0})
    assert np.any(tf.reduce_sum(samples, axis=1).numpy() != 2.0)
    assert log_probabilities.shape == (64,)
    assert log_probabilities.dtype == tf.float32
    assert log_amplitudes.shape == (64,)
    assert log_amplitudes.dtype == tf.complex64
    np.testing.assert_allclose(
        tf.math.real(log_amplitudes).numpy(),
        (0.5 * log_probabilities).numpy(),
        rtol=0.0,
        atol=0.0,
    )
    assert np.any(np.abs(tf.math.imag(log_amplitudes).numpy()) > 1e-6)


def test_exact_l2_probability_normalization():
    model = SnakeTKANNQS(2, units=4, seed=13)
    configurations = all_binary_configurations(4)
    log_probabilities, _ = model.log_probsamps(configurations)
    np.testing.assert_allclose(
        tf.reduce_sum(tf.exp(log_probabilities)).numpy(),
        1.0,
        rtol=1e-6,
        atol=1e-6,
    )


def test_batch_independence_for_safe_single_branch_core():
    model = SnakeTKANNQS(2, units=4, seed=17)
    target = tf.constant([[0.0, 1.0, 1.0, 0.0]])
    companions = tf.constant(
        [
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
        ]
    )
    target_log_probability, target_log_amplitude = model.log_probsamps(target)
    batch_log_probability, batch_log_amplitude = model.log_probsamps(
        tf.concat((target, companions), axis=0)
    )
    np.testing.assert_allclose(batch_log_probability[0], target_log_probability[0])
    np.testing.assert_allclose(batch_log_amplitude[0], target_log_amplitude[0])


def test_full_batch_permutation_invariance():
    model = SnakeTKANNQS(2, units=4, seed=18)
    configurations = all_binary_configurations(4)
    permutation = tf.constant([7, 1, 12, 3, 15, 0, 9, 5, 10, 2, 14, 6, 11, 4, 13, 8])
    original_probability, original_amplitude = model.log_probsamps(configurations)
    permuted_probability, permuted_amplitude = model.log_probsamps(
        tf.gather(configurations, permutation)
    )
    inverse = tf.argsort(permutation)
    np.testing.assert_allclose(tf.gather(permuted_probability, inverse), original_probability)
    np.testing.assert_allclose(tf.gather(permuted_amplitude, inverse), original_amplitude)


def test_next_spin_distribution_is_invariant_to_future_suffix():
    model = SnakeTKANNQS(3, units=4, seed=20)
    first_snake = tf.constant([[0, 1, 0, 1, 1, 0, 0, 1, 0]], tf.int32)
    second_snake = tf.constant([[0, 1, 0, 1, 0, 1, 1, 0, 1]], tf.int32)
    prefix_length = 4
    np.testing.assert_array_equal(
        first_snake[:, :prefix_length], second_snake[:, :prefix_length]
    )

    def next_probability(sequence):
        previous_spin = tf.zeros((1, 2), tf.float32)
        state = model._zero_states(1)
        for index in range(prefix_length + 1):
            hidden, state = model.cell(previous_spin, state, training=False)
            if index == prefix_length:
                return model._site_probabilities(hidden)
            previous_spin = tf.one_hot(sequence[:, index], 2, dtype=tf.float32)

    np.testing.assert_allclose(next_probability(first_snake), next_probability(second_snake))


def test_sampler_frequencies_match_scored_l2_distribution():
    model = SnakeTKANNQS(2, units=4, seed=19)
    configurations = all_binary_configurations(4)
    log_probabilities, _ = model.log_probsamps(configurations)
    expected = tf.exp(log_probabilities).numpy()
    samples = model.sample(4096).numpy().astype(np.int32)
    codes = samples[:, 0] * 8 + samples[:, 1] * 4 + samples[:, 2] * 2 + samples[:, 3]
    observed = np.bincount(codes, minlength=16) / len(codes)
    assert np.max(np.abs(observed - expected)) < 0.05


def test_all_tkan_kan_and_head_variables_receive_finite_gradients():
    model = SnakeTKANNQS(2, units=4, seed=23)
    configurations = all_binary_configurations(4)
    with tf.GradientTape() as tape:
        log_probabilities, log_amplitudes = model.log_probsamps(configurations)
        loss = tf.reduce_sum(log_probabilities) + tf.reduce_sum(tf.math.imag(log_amplitudes))
    gradients = tape.gradient(loss, model.trainable_variables)
    assert all(gradient is not None for gradient in gradients)
    assert all(bool(tf.reduce_all(tf.math.is_finite(gradient))) for gradient in gradients)
    assert all(float(tf.linalg.global_norm([gradient])) > 0.0 for gradient in gradients)


def test_l10_j1_j2_bond_topology_is_full_square_plaquette():
    j1 = periodic_square_j1_bonds(10)
    j2 = periodic_square_j2_bonds(10)
    canonical_j1 = {tuple(sorted(bond)) for bond in j1}
    canonical_j2 = {tuple(sorted(bond)) for bond in j2}
    assert len(j1) == len(canonical_j1) == 200
    assert len(j2) == len(canonical_j2) == 200
    assert canonical_j1.isdisjoint(canonical_j2)
    for first, second in j2:
        x1, y1 = divmod(first, 10)
        x2, y2 = divmod(second, 10)
        assert (x2 - x1) % 10 == 1
        assert (y2 - y1) % 10 in (1, 9)
    for site in range(100):
        assert sum(site in bond for bond in canonical_j1) == 4
        assert sum(site in bond for bond in canonical_j2) == 4


def test_j2_zero_matches_nearest_neighbour_heisenberg():
    model = SnakeTKANNQS(3, units=4, seed=29)
    samples = model.sample(3)
    _, log_amplitudes = model.log_probsamps(samples)
    heisenberg = HeisenbergHamiltonian(3, bond_chunk=6)
    j1_only = J1J2Hamiltonian(3, j2=0.0, bond_chunk=6)
    np.testing.assert_allclose(
        j1_only(model, samples, log_amplitudes).numpy(),
        heisenberg(model, samples, log_amplitudes).numpy(),
        rtol=1e-6,
        atol=1e-6,
    )


def test_new_heisenberg_local_energy_matches_original_implementation():
    spec = importlib.util.spec_from_file_location(
        "original_parity_physics",
        WORKSPACE / "parityAffect" / "physics.py",
    )
    original_physics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original_physics)
    model = SnakeTKANNQS(3, units=4, seed=30)
    samples = model.sample(3)
    _, log_amplitudes = model.log_probsamps(samples)
    original = original_physics.HeisenbergHamiltonian(3, bond_chunk=6)
    isolated = HeisenbergHamiltonian(3, bond_chunk=6)
    np.testing.assert_allclose(
        isolated(model, samples, log_amplitudes),
        original(model, samples, log_amplitudes),
        rtol=0.0,
        atol=0.0,
    )


def test_fixed_j1_j2_local_energy_matches_explicit_bond_sum():
    model = SnakeTKANNQS(3, units=4, seed=31)
    sample = tf.constant([[float((x + y) % 2) for x in range(3) for y in range(3)]])
    _, original_log_amplitude = model.log_probsamps(sample)
    hamiltonian = J1J2Hamiltonian(3, j2=0.5, bond_chunk=7)
    actual = hamiltonian(model, sample, original_log_amplitude)[0]

    spins = 2.0 * sample[0].numpy() - 1.0
    expected = 0.0j
    bonds_and_weights = [
        *((bond, 1.0) for bond in periodic_square_j1_bonds(3)),
        *((bond, 0.5) for bond in periodic_square_j2_bonds(3)),
    ]
    for (first, second), weight in bonds_and_weights:
        expected += 0.25 * weight * spins[first] * spins[second]
        if spins[first] != spins[second]:
            flipped = sample.numpy().copy()
            flipped[0, first] = 1.0 - flipped[0, first]
            flipped[0, second] = 1.0 - flipped[0, second]
            _, flipped_log_amplitude = model.log_probsamps(tf.constant(flipped))
            expected += 0.5 * weight * np.exp(
                flipped_log_amplitude.numpy()[0] - original_log_amplitude.numpy()[0]
            )
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-5, atol=1e-5)


def test_one_vmc_update_is_finite_for_both_hamiltonians():
    for index, hamiltonian in enumerate(
        (HeisenbergHamiltonian(2, 4), J1J2Hamiltonian(2, 0.5, 4))
    ):
        model = SnakeTKANNQS(2, units=4, seed=37 + index)
        optimizer = tf.keras.optimizers.Adam(5e-5)
        before = [variable.numpy().copy() for variable in model.trainable_variables]
        values = make_train_step(
            model,
            hamiltonian,
            optimizer,
            samples_per_step=4,
            energy_sample_chunk=2,
        )()
        assert all(bool(tf.reduce_all(tf.math.is_finite(value))) for value in values)
        assert all(
            bool(tf.reduce_all(tf.math.is_finite(variable.value)))
            for variable in model.trainable_variables
        )
        assert any(
            np.any(before_value != variable.numpy())
            for before_value, variable in zip(before, model.trainable_variables)
        )


def test_checkpoint_restores_across_lattice_sizes(tmp_path):
    source = SnakeTKANNQS(2, units=4, seed=41)
    for index, variable in enumerate(source.trainable_variables, start=1):
        variable.assign(tf.ones_like(variable) * index / 100.0)
    checkpoint = tf.train.Checkpoint(model=source).write(str(tmp_path / "model"))
    target = SnakeTKANNQS(4, units=4, seed=43)
    tf.train.Checkpoint(model=target).restore(checkpoint)
    assert target.L == 4
    for expected, restored in zip(source.trainable_variables, target.trainable_variables):
        np.testing.assert_allclose(restored.numpy(), expected.numpy())


def test_training_and_evaluation_workflow_files_are_byte_identical():
    pairs = (
        (WORKSPACE / "parityAffect" / "train.py", PROJECT / "train.py"),
        (WORKSPACE / "parityAffect" / "evaluate.py", PROJECT / "evaluate.py"),
    )
    for original, isolated in pairs:
        assert hashlib.sha256(original.read_bytes()).digest() == hashlib.sha256(
            isolated.read_bytes()
        ).digest()


def test_original_tkan_source_hash_is_unchanged():
    source = WORKSPACE / "TKAN" / "OriginalModel" / "tkan" / "tkan.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == (
        "8e82d5655eb709e2b354c45ebc81f3c26d0f7a7a4a2bed486a6f7c0cf5ceaed5"
    )
