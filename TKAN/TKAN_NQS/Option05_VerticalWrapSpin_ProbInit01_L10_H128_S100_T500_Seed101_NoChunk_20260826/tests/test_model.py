import numpy as np
import tensorflow as tf
from prob_init_model import VerticalWrapSpinProbInit01NQS,VerticalWrapSpinNQS,build_model
from protocol import EXPECTED_PARAMETER_COUNT,experiment_protocol
from run_experiment import HeisenbergHamiltonian,make_train_step,verified_sources

def states4(): return tf.cast(tf.bitwise.bitwise_and(tf.range(16,dtype=tf.int32)[:,None]//(2**tf.range(4,dtype=tf.int32)[None,:]),1),tf.float32)

def test_contract_init_and_params():
 s=verified_sources(); assert len(s)==19; p=experiment_protocol(s); assert p["parameter_count"]==EXPECTED_PARAMETER_COUNT and p["apply_marshall_sign"] is False and p["chunking"] is False
 parent=VerticalWrapSpinNQS(2,8,101); model=build_model(2,8,101); assert model.parameter_count==parent.parameter_count
 np.testing.assert_allclose(model.probability_head.kernel.numpy(),0.1*parent.probability_head.kernel.numpy(),rtol=0.0,atol=0.0)
 for a,b in zip(parent.cell.trainable_variables,model.cell.trainable_variables): np.testing.assert_allclose(a.numpy(),b.numpy(),rtol=0.0,atol=0.0)

def test_normalization_update_large_scoring():
 m=build_model(2,8,101); s=states4(); lp,lpsi=m.log_probsamps(s); np.testing.assert_allclose(tf.reduce_sum(tf.exp(lp)).numpy(),1.0,atol=1e-5); np.testing.assert_allclose(tf.math.real(lpsi).numpy(),0.5*lp.numpy(),atol=1e-6)
 opt=tf.keras.optimizers.Adam(5e-4); out=make_train_step(m,HeisenbergHamiltonian(2),opt,samples_per_step=4)(); assert all(np.all(np.isfinite(x.numpy())) for x in out)
 large=m.log_probsamps(tf.zeros((20_000,4),tf.float32)); assert np.all(np.isfinite(large[0].numpy())) and np.all(np.isfinite(large[1].numpy()))
