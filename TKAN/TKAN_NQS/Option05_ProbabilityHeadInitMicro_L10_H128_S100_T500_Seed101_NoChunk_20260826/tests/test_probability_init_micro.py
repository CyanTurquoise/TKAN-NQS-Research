"""Contracts for the 0.11 and 0.115 probability-head initialization arms."""

import numpy as np
import tensorflow as tf

from init_models import ARM_SCALES, ScaledProbabilityHeadInitNQS, build_model
from protocol import EXPECTED_PARAMETER_COUNT, experiment_protocol
from run_arm import HeisenbergHamiltonian, make_train_step, verified_sources


def binary_l2_states():
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(16, dtype=tf.int32)[:, None]
            // (2 ** tf.range(4, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def test_protocol_hashes_capacity_and_initialization_isolation():
    sources = verified_sources()
    assert len(sources) == 27
    for arm_id, scale in ARM_SCALES.items():
        protocol = experiment_protocol(arm_id, sources)
        assert protocol["parameter_count"] == EXPECTED_PARAMETER_COUNT
        assert protocol["isolated_change"]["variant_scale"] == scale
        assert protocol["apply_marshall_sign"] is False
        assert protocol["chunking"] is False
        parent = ScaledProbabilityHeadInitNQS(2, 8, 101, kernel_scale=1.0)
        variant = build_model(arm_id, 2, 8, 101)
        assert variant.parameter_count == parent.parameter_count
        np.testing.assert_allclose(
            variant.probability_head.kernel.numpy(),
            scale * parent.probability_head.kernel.numpy(),
            rtol=0.0,
            atol=0.0,
        )
        for parent_variable, variant_variable in zip(
            parent.cell.trainable_variables, variant.cell.trainable_variables
        ):
            np.testing.assert_allclose(
                parent_variable.numpy(),
                variant_variable.numpy(),
                rtol=0.0,
                atol=0.0,
            )
        np.testing.assert_allclose(
            parent.phase_head.kernel.numpy(),
            variant.phase_head.kernel.numpy(),
            rtol=0.0,
            atol=0.0,
        )


def test_normalization_batch_contracts_and_full_batch_smoke():
    states = binary_l2_states()
    for arm_id in ARM_SCALES:
        model = build_model(arm_id, 2, 8, 101)
        logp, logpsi = model.log_probsamps(states)
        np.testing.assert_allclose(
            tf.reduce_sum(tf.exp(logp)).numpy(), 1.0, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            tf.math.real(logpsi).numpy(), (0.5 * logp).numpy(), atol=1e-6
        )
        singleton = model.log_probsamps(states[:1])
        np.testing.assert_allclose(logp[:1].numpy(), singleton[0].numpy(), atol=1e-6)
        np.testing.assert_allclose(
            logpsi[:1].numpy(), singleton[1].numpy(), atol=1e-6
        )
        optimizer = tf.keras.optimizers.Adam(5e-4)
        outputs = make_train_step(
            model,
            HeisenbergHamiltonian(2),
            optimizer,
            samples_per_step=4,
        )()
        assert all(np.all(np.isfinite(value.numpy())) for value in outputs)
        large = model.log_probsamps(tf.zeros((20_000, 4), tf.float32))
        assert np.all(np.isfinite(large[0].numpy()))
        assert np.all(np.isfinite(large[1].numpy()))
