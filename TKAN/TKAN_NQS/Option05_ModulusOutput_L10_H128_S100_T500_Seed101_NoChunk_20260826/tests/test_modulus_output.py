"""Contracts for square-modulus autoregressive probability normalization."""

import numpy as np
import tensorflow as tf

from modulus_model import ModulusOutputNQS,VerticalWrapSpinHiddenNQS,build_model
from protocol import EXPECTED_PARAMETER_COUNT,experiment_protocol
from run_experiment import HeisenbergHamiltonian,make_train_step,verified_sources

def states4():
 return tf.cast(tf.bitwise.bitwise_and(tf.range(16,dtype=tf.int32)[:,None]//(2**tf.range(4,dtype=tf.int32)[None,:]),1),tf.float32)

def test_protocol_sources_parameters_and_exact_weights():
 sources=verified_sources(); assert len(sources)==19; p=experiment_protocol(sources)
 assert p["parameter_count"]==EXPECTED_PARAMETER_COUNT and p["isolated_change"]["trainable_parameters_added"]==0
 assert p["isolated_change"]["no_epsilon_or_clamp"] is True and p["apply_marshall_sign"] is False and p["chunking"] is False
 parent=VerticalWrapSpinHiddenNQS(2,8,101); model=ModulusOutputNQS(2,8,101)
 assert model.parameter_count==parent.parameter_count
 for a,b in zip(parent.trainable_variables,model.trainable_variables): np.testing.assert_allclose(a.numpy(),b.numpy(),rtol=0.0,atol=0.0)

def test_modulus_equation_is_normalized_and_differs_from_softmax():
 model=ModulusOutputNQS(2,8,101); hidden=tf.random.stateless_normal((7,8),seed=(1,2))
 raw=model.probability_head(hidden); logp=model._site_logits(hidden); expected=tf.square(raw)/tf.reduce_sum(tf.square(raw),axis=1,keepdims=True)
 np.testing.assert_allclose(tf.exp(logp).numpy(),expected.numpy(),rtol=1e-6,atol=1e-6)
 np.testing.assert_allclose(tf.reduce_sum(tf.exp(logp),axis=1).numpy(),np.ones(7),atol=1e-6)
 assert not np.allclose(tf.exp(logp).numpy(),tf.nn.softmax(raw,axis=1).numpy())

def test_exact_normalization_batch_independence_permutation():
 m=ModulusOutputNQS(2,8,101); s=states4(); lp,lpsi=m.log_probsamps(s)
 assert np.all(np.isfinite(lp.numpy())) and np.all(np.isfinite(lpsi.numpy()))
 np.testing.assert_allclose(tf.reduce_sum(tf.exp(lp)).numpy(),1.0,rtol=1e-5,atol=1e-5); np.testing.assert_allclose(tf.math.real(lpsi).numpy(),(0.5*lp).numpy(),atol=1e-6)
 single=m.log_probsamps(s[:1]); np.testing.assert_allclose(lp[:1].numpy(),single[0].numpy(),atol=1e-6); np.testing.assert_allclose(lpsi[:1].numpy(),single[1].numpy(),atol=1e-6)
 perm=tf.range(15,-1,-1); inv=tf.argsort(perm); out=m.log_probsamps(tf.gather(s,perm)); np.testing.assert_allclose(lp.numpy(),tf.gather(out[0],inv).numpy(),atol=1e-6); np.testing.assert_allclose(lpsi.numpy(),tf.gather(out[1],inv).numpy(),atol=1e-6)

def test_full_update_and_large_scoring_are_finite():
 m=ModulusOutputNQS(2,8,101); opt=tf.keras.optimizers.Adam(5e-4)
 out=make_train_step(m,HeisenbergHamiltonian(2),opt,samples_per_step=4)(); assert all(np.all(np.isfinite(x.numpy())) for x in out)
 lp,lpsi=m.log_probsamps(tf.zeros((20_000,4),tf.float32)); assert lp.shape==(20_000,) and lpsi.shape==(20_000,); assert np.all(np.isfinite(lp.numpy())) and np.all(np.isfinite(lpsi.numpy()))
