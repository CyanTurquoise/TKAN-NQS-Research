"""Contracts for a periodic-wrap spin candidate-only map."""

import numpy as np
import tensorflow as tf

from protocol import EXPECTED_PARAMETER_COUNT,experiment_protocol
from run_experiment import HeisenbergHamiltonian,make_train_step,verified_sources
from wrap_candidate_model import VerticalWrapSpinCandidateNQS,VerticalWrapSpinNQS,build_model

def states4():
 return tf.cast(tf.bitwise.bitwise_and(tf.range(16,dtype=tf.int32)[:,None]//(2**tf.range(4,dtype=tf.int32)[None,:]),1),tf.float32)

def test_protocol_capacity_zero_kernel_and_sources():
 sources=verified_sources(); assert len(sources)==19; p=experiment_protocol(sources)
 assert p["parameter_count"]==EXPECTED_PARAMETER_COUNT and p["parameter_difference_vs_moss"]==382
 assert p["isolated_change"]["trainable_parameters_added"]==256 and p["apply_marshall_sign"] is False and p["chunking"] is False
 m=build_model(); assert m.parameter_count==EXPECTED_PARAMETER_COUNT
 np.testing.assert_array_equal(m.cell.boundary_spin_candidate_kernel.numpy(),np.zeros((2,128),np.float32))

def test_parent_variables_and_initial_wavefunction_exact():
 p=VerticalWrapSpinNQS(2,8,101); v=VerticalWrapSpinCandidateNQS(2,8,101)
 common=[*v.trainable_variables[:5],*v.trainable_variables[6:]]; assert len(common)==len(p.trainable_variables)
 for a,b in zip(p.trainable_variables,common): np.testing.assert_allclose(a.numpy(),b.numpy(),rtol=0.0,atol=0.0)
 s=states4(); a=p.log_probsamps(s); b=v.log_probsamps(s)
 np.testing.assert_allclose(a[0].numpy(),b[0].numpy(),rtol=0.0,atol=0.0); np.testing.assert_allclose(a[1].numpy(),b[1].numpy(),rtol=0.0,atol=0.0)

def test_normalization_batch_independence_permutation():
 m=VerticalWrapSpinCandidateNQS(2,8,101); s=states4(); lp,lpsi=m.log_probsamps(s)
 np.testing.assert_allclose(tf.reduce_sum(tf.exp(lp)).numpy(),1.0,rtol=1e-5,atol=1e-5); np.testing.assert_allclose(tf.math.real(lpsi).numpy(),(0.5*lp).numpy(),atol=1e-6)
 single=m.log_probsamps(s[:1]); np.testing.assert_allclose(lp[:1].numpy(),single[0].numpy(),atol=1e-6); np.testing.assert_allclose(lpsi[:1].numpy(),single[1].numpy(),atol=1e-6)
 perm=tf.range(15,-1,-1); inv=tf.argsort(perm); out=m.log_probsamps(tf.gather(s,perm)); np.testing.assert_allclose(lp.numpy(),tf.gather(out[0],inv).numpy(),atol=1e-6); np.testing.assert_allclose(lpsi.numpy(),tf.gather(out[1],inv).numpy(),atol=1e-6)

def test_update_activates_kernel_and_large_scoring_finite():
 m=VerticalWrapSpinCandidateNQS(2,8,101); k=m.cell.boundary_spin_candidate_kernel; opt=tf.keras.optimizers.Adam(5e-4)
 out=make_train_step(m,HeisenbergHamiltonian(2),opt,samples_per_step=4)(); assert all(np.all(np.isfinite(x.numpy())) for x in out); assert np.any(k.numpy()!=0.0)
 lp,lpsi=m.log_probsamps(tf.zeros((20_000,4),tf.float32)); assert lp.shape==(20_000,) and lpsi.shape==(20_000,); assert np.all(np.isfinite(lp.numpy())) and np.all(np.isfinite(lpsi.numpy()))
