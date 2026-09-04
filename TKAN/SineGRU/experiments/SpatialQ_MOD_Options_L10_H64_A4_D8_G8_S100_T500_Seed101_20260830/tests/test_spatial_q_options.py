import inspect
import itertools

import numpy as np
import tensorflow as tf

from physics import BarePeriodicHeisenbergHamiltonian
from protocol import EXPECTED_PARAMETER_COUNTS, experiment_protocol
from spatial_q_nqs import SpatialQModulusNQS
from train import make_train_step


def make_model(mode, seed=211, lattice_size=2):
    return SpatialQModulusNQS(
        lattice_size,
        q_mode=mode,
        use_complex=True,
        h_symmetries=False,
        seed=seed,
    )


def test_locked_protocols_parameter_counts_and_no_defensive_options():
    for mode in ("avg4", "two_dir", "four_dir"):
        protocol = experiment_protocol(mode, 10, 100, 500, 5e-4, 101, {})
        assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNTS[mode]
        assert protocol["use_complex"] is True
        assert protocol["apply_marshall_sign"] is False
        assert protocol["h_symmetries_u1"] is False
        assert protocol["l_symmetries_c4v"] is False
        assert protocol["spin_parity"] is False
        assert protocol["gradient_clip"] is None
        assert protocol["denominator_epsilon"] is None
        assert protocol["automatic_nan_repair"] is False
        assert protocol["probability_clipping"] is False
        assert protocol["connected_configurations_per_step"] == 20_000


def test_exact_counts_shapes_and_shared_seeded_parameters():
    models = {mode: make_model(mode, seed=223) for mode in ("avg4", "two_dir", "four_dir")}
    assert models["avg4"].parameter_count == 56_540
    assert models["two_dir"].parameter_count == 56_740
    assert models["four_dir"].parameter_count == 57_140
    assert all(
        sum(int(np.prod(variable.shape)) for variable in model.non_trainable_variables)
        == 160
        for model in models.values()
    )
    for model in models.values():
        assert model.cell.branch_state_kernel.shape == (5, 8, 4)
        assert model.cell.branch_state_coefficients.shape == (5, 16)
    assert [variable.shape for variable in models["two_dir"].cell.additional_branch_state_kernels] == [(5, 8, 4)]
    assert [variable.shape for variable in models["two_dir"].cell.additional_branch_state_coefficients] == [(5, 8)]
    assert [variable.shape for variable in models["four_dir"].cell.additional_branch_state_kernels] == [(5, 8, 4)] * 3
    assert [variable.shape for variable in models["four_dir"].cell.additional_branch_state_coefficients] == [(5, 8)] * 3
    shared_attributes = (
        "candidate_hidden_kernel",
        "update_hidden_kernel",
        "candidate_bias",
        "update_bias",
        "merge_kernel",
        "branch_spin_kernel",
        "branch_state_kernel",
        "branch_state_coefficients",
        "candidate_spin_weight",
        "update_spin_weight",
    )
    for attribute in shared_attributes:
        reference = getattr(models["avg4"].cell, attribute)
        for mode in ("two_dir", "four_dir"):
            np.testing.assert_allclose(reference, getattr(models[mode].cell, attribute))
    np.testing.assert_allclose(
        models["two_dir"].cell.additional_branch_state_kernels[0],
        models["four_dir"].cell.additional_branch_state_kernels[0],
    )
    np.testing.assert_allclose(models["avg4"].dense.kernel, models["four_dir"].dense.kernel)
    np.testing.assert_allclose(
        models["avg4"].dense_phase.kernel,
        models["four_dir"].dense_phase.kernel,
    )


def test_spatial_neighbour_order_and_direction_usage():
    sentinels = {
        (-1, 0): tf.ones((1, 5, 8)) * 1.0,
        (0, -1): tf.ones((1, 5, 8)) * 2.0,
        (1, 0): tf.ones((1, 5, 8)) * 4.0,
        (0, 1): tf.ones((1, 5, 8)) * 8.0,
    }
    avg_model = make_model("avg4", seed=227)
    neighbours = avg_model._q_neighbours(0, 0, sentinels)
    np.testing.assert_allclose([float(tf.reduce_mean(value)) for value in neighbours], (1.0, 2.0, 4.0, 8.0))
    spin_context = tf.zeros((1, 8), tf.float32)
    avg_context, avg_new = avg_model.cell.branch_forward_spatial(spin_context, neighbours)
    mean_q = tf.ones((1, 5, 8), tf.float32) * 3.75
    mean_context, mean_new = avg_model.cell.branch_forward_spatial(
        spin_context,
        (mean_q, mean_q, mean_q, mean_q),
    )
    np.testing.assert_allclose(avg_context, mean_context, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(avg_new, mean_new, rtol=0.0, atol=1e-6)
    two_model = make_model("two_dir", seed=229)
    two_context, two_new = two_model.cell.branch_forward_spatial(spin_context, neighbours)
    changed_future = (neighbours[0], neighbours[1], neighbours[2] * 100.0, neighbours[3] * 100.0)
    two_context_changed, two_new_changed = two_model.cell.branch_forward_spatial(spin_context, changed_future)
    np.testing.assert_allclose(two_context, two_context_changed, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(two_new, two_new_changed, rtol=0.0, atol=0.0)
    four_model = make_model("four_dir", seed=233)
    four_context, four_new = four_model.cell.branch_forward_spatial(spin_context, neighbours)
    four_context_changed, four_new_changed = four_model.cell.branch_forward_spatial(spin_context, changed_future)
    assert not np.allclose(four_context, four_context_changed)
    assert not np.allclose(four_new, four_new_changed)


def test_exact_normalization_prefix_causality_and_batch_independence():
    configurations = tf.constant(
        list(itertools.product((0.0, 1.0), repeat=4)),
        tf.float32,
    )
    for mode in ("avg4", "two_dir", "four_dir"):
        model = make_model(mode, seed=239)
        log_probabilities, _ = model.log_probsamps(
            configurations,
            symmetrize=False,
            parity=False,
        )
        np.testing.assert_allclose(
            tf.reduce_sum(tf.exp(log_probabilities)),
            1.0,
            rtol=1e-6,
            atol=1e-6,
        )
        target = tf.constant([[0.0, 1.0, 1.0, 0.0]])
        companions = tf.constant(((1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0)))
        np.testing.assert_allclose(
            model(target)[0],
            model(tf.concat((target, companions), axis=0))[0],
            rtol=0.0,
            atol=1e-6,
        )
    for mode in ("avg4", "two_dir", "four_dir"):
        model = make_model(mode, seed=241, lattice_size=3)
        for changed_position in range(9):
            first = np.zeros((9,), np.float32)
            second = first.copy()
            second[model.scan_indices.numpy()[changed_position:]] = 1.0
            probabilities = model.modulus_probabilities(
                model(tf.constant(np.stack((first, second))))
            )
            snake_probabilities = tf.gather(probabilities, model.scan_indices, axis=1)
            np.testing.assert_allclose(
                snake_probabilities[0, : changed_position + 1],
                snake_probabilities[1, : changed_position + 1],
                rtol=0.0,
                atol=1e-6,
            )


def test_square_modulus_has_no_epsilon_or_repair():
    model = make_model("avg4", seed=251)
    raw = tf.constant(((1.0, 2.0), (-3.0, 4.0)), tf.float32)
    probabilities = model.modulus_probabilities(raw)
    np.testing.assert_allclose(probabilities, ((0.2, 0.8), (0.36, 0.64)), atol=1e-7)
    np.testing.assert_allclose(model.modulus_probabilities(37.0 * raw), probabilities, rtol=1e-6)
    assert bool(
        tf.reduce_all(
            tf.math.is_nan(model.modulus_probabilities(tf.zeros((1, 2))))
        )
    )
    source = inspect.getsource(SpatialQModulusNQS) + inspect.getsource(make_train_step)
    for forbidden in (
        "clip_by_value",
        "nan_to_num",
        "divide_no_nan",
        "epsilon",
        "fallback",
        "try:",
        "except",
    ):
        assert forbidden not in source


def test_one_finite_vmc_update_per_variant_and_extra_variables_change():
    hamiltonian = BarePeriodicHeisenbergHamiltonian(2)
    for index, mode in enumerate(("avg4", "two_dir", "four_dir")):
        model = make_model(mode, seed=257 + index)
        optimizer = tf.keras.optimizers.Adam(5e-4)
        before = [variable.numpy().copy() for variable in model.trainable_variables]
        outputs = make_train_step(model, hamiltonian, optimizer, 4)()
        assert all(
            bool(tf.reduce_all(tf.math.is_finite(tf.cast(output, tf.float32))))
            for output in outputs
        )
        assert any(
            np.any(reference != variable.numpy())
            for reference, variable in zip(before, model.trainable_variables)
        )
        if mode != "avg4":
            for variable in (
                list(model.cell.additional_branch_state_kernels)
                + list(model.cell.additional_branch_state_coefficients)
            ):
                gradient_index = next(
                    position
                    for position, candidate in enumerate(model.trainable_variables)
                    if candidate is variable
                )
                assert np.any(before[gradient_index] != variable.numpy())
