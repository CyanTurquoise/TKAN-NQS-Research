"""Contracts for tied vertical-wrap spin maps with branchwise scales."""

import numpy as np
import tensorflow as tf

from protocol import EXPECTED_PARAMETER_COUNT, experiment_protocol
from run_experiment import HeisenbergHamiltonian, make_train_step, verified_sources
from tied_wrap_model import RowTurnSpinResetNQS, TiedVerticalWrapSpinNQS, build_model


def all_binary_states(num_spins):
    return tf.cast(
        tf.bitwise.bitwise_and(
            tf.range(2**num_spins, dtype=tf.int32)[:, None]
            // (2 ** tf.range(num_spins, dtype=tf.int32)[None, :]),
            1,
        ),
        tf.float32,
    )


def test_protocol_sources_capacity_and_unit_scales():
    sources=verified_sources(); assert len(sources)==18
    protocol=experiment_protocol(sources)
    assert protocol["parameter_count"]==EXPECTED_PARAMETER_COUNT
    assert protocol["parameter_difference_vs_moss"]==91
    assert protocol["isolated_change"]["parameter_count_vs_row_winner"]==5
    assert protocol["apply_marshall_sign"] is False and protocol["chunking"] is False
    model=build_model(); assert model.parameter_count==EXPECTED_PARAMETER_COUNT
    np.testing.assert_array_equal(model.cell.vertical_wrap_spin_scale.numpy(),np.ones(5,np.float32))


def test_parent_variables_and_initial_wavefunction_exact():
    parent=RowTurnSpinResetNQS(2,8,101); variant=TiedVerticalWrapSpinNQS(2,8,101)
    common=[*variant.trainable_variables[:4],*variant.trainable_variables[5:]]
    assert len(parent.trainable_variables)==len(common)
    for p,v in zip(parent.trainable_variables,common):
        np.testing.assert_allclose(p.numpy(),v.numpy(),rtol=0.0,atol=0.0)
    states=all_binary_states(4); a=parent.log_probsamps(states); b=variant.log_probsamps(states)
    np.testing.assert_allclose(a[0].numpy(),b[0].numpy(),rtol=0.0,atol=0.0)
    np.testing.assert_allclose(a[1].numpy(),b[1].numpy(),rtol=0.0,atol=0.0)


def test_normalization_batch_independence_and_permutation():
    model=TiedVerticalWrapSpinNQS(2,8,101); states=all_binary_states(4)
    logp,logpsi=model.log_probsamps(states)
    np.testing.assert_allclose(tf.reduce_sum(tf.exp(logp)).numpy(),1.0,rtol=1e-5,atol=1e-5)
    np.testing.assert_allclose(tf.math.real(logpsi).numpy(),(0.5*logp).numpy(),atol=1e-6)
    singleton=model.log_probsamps(states[:1]); np.testing.assert_allclose(logp[:1].numpy(),singleton[0].numpy(),atol=1e-6); np.testing.assert_allclose(logpsi[:1].numpy(),singleton[1].numpy(),atol=1e-6)
    permutation=tf.range(15,-1,-1); inverse=tf.argsort(permutation); permuted=model.log_probsamps(tf.gather(states,permutation))
    np.testing.assert_allclose(logp.numpy(),tf.gather(permuted[0],inverse).numpy(),atol=1e-6); np.testing.assert_allclose(logpsi.numpy(),tf.gather(permuted[1],inverse).numpy(),atol=1e-6)


def test_two_updates_activate_scales_and_large_scoring_is_finite():
    model=TiedVerticalWrapSpinNQS(2,8,101); scales=model.cell.vertical_wrap_spin_scale
    optimizer=tf.keras.optimizers.Adam(5e-4); step=make_train_step(model,HeisenbergHamiltonian(2),optimizer,samples_per_step=4)
    first=step(); second=step(); assert all(np.all(np.isfinite(v.numpy())) for v in (*first,*second))
    assert np.any(scales.numpy()!=1.0)
    repeated=tf.zeros((20_000,4),tf.float32); logp,logpsi=model.log_probsamps(repeated)
    assert logp.shape==(20_000,) and logpsi.shape==(20_000,)
    assert np.all(np.isfinite(logp.numpy())) and np.all(np.isfinite(logpsi.numpy()))
