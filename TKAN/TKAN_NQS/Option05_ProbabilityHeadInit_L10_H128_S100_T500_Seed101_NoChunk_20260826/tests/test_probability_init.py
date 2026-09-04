"""Contracts for zero and 0.1x probability-head initialization."""

import numpy as np
import tensorflow as tf

from init_models import ARM_SCALES,ScaledProbabilityHeadInitNQS,build_model
from protocol import EXPECTED_PARAMETER_COUNT,experiment_protocol
from run_arm import HeisenbergHamiltonian,make_train_step,verified_sources

def states4():
 return tf.cast(tf.bitwise.bitwise_and(tf.range(16,dtype=tf.int32)[:,None]//(2**tf.range(4,dtype=tf.int32)[None,:]),1),tf.float32)

def test_protocol_sources_counts_and_initial_kernels():
 sources=verified_sources(); assert len(sources)==19
 for arm,scale in ARM_SCALES.items():
  p=experiment_protocol(arm,sources); assert p["parameter_count"]==EXPECTED_PARAMETER_COUNT and p["isolated_change"]["variant_scale"]==scale
  assert p["apply_marshall_sign"] is False and p["chunking"] is False
  parent=ScaledProbabilityHeadInitNQS(2,8,101,kernel_scale=1.0); model=build_model(arm,2,8,101)
  assert model.parameter_count==parent.parameter_count
  np.testing.assert_allclose(model.probability_head.kernel.numpy(),scale*parent.probability_head.kernel.numpy(),rtol=0.0,atol=0.0)
  for a,b in zip(parent.cell.trainable_variables,model.cell.trainable_variables): np.testing.assert_allclose(a.numpy(),b.numpy(),rtol=0.0,atol=0.0)
  np.testing.assert_allclose(parent.phase_head.kernel.numpy(),model.phase_head.kernel.numpy(),rtol=0.0,atol=0.0)

def test_zero_head_is_exact_uniform_distribution():
 model=build_model("zero_probability_head",2,8,101); s=states4(); lp,_=model.log_probsamps(s)
 np.testing.assert_allclose(lp.numpy(),np.full(16,-4*np.log(2),np.float32),rtol=1e-6,atol=1e-6)
 np.testing.assert_allclose(tf.reduce_sum(tf.exp(lp)).numpy(),1.0,atol=1e-6)

def test_normalization_batch_independence_and_updates():
 s=states4()
 for arm in ARM_SCALES:
  model=build_model(arm,2,8,101); lp,lpsi=model.log_probsamps(s)
  np.testing.assert_allclose(tf.reduce_sum(tf.exp(lp)).numpy(),1.0,rtol=1e-5,atol=1e-5); np.testing.assert_allclose(tf.math.real(lpsi).numpy(),(0.5*lp).numpy(),atol=1e-6)
  single=model.log_probsamps(s[:1]); np.testing.assert_allclose(lp[:1].numpy(),single[0].numpy(),atol=1e-6); np.testing.assert_allclose(lpsi[:1].numpy(),single[1].numpy(),atol=1e-6)
  opt=tf.keras.optimizers.Adam(5e-4); out=make_train_step(model,HeisenbergHamiltonian(2),opt,samples_per_step=4)(); assert all(np.all(np.isfinite(x.numpy())) for x in out)
  large=model.log_probsamps(tf.zeros((20_000,4),tf.float32)); assert np.all(np.isfinite(large[0].numpy())) and np.all(np.isfinite(large[1].numpy()))
