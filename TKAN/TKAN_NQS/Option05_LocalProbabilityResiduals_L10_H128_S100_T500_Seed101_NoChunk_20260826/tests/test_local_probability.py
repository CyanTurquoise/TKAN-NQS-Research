import numpy as np
import tensorflow as tf
from local_probability_model import LocalProbabilityResidualNQS,VerticalWrapSpinHiddenNQS,build_model
from protocol import EXPECTED_PARAMETER_COUNT,experiment_protocol
from run_experiment import HeisenbergHamiltonian,make_train_step,verified_sources

def states4(): return tf.cast(tf.bitwise.bitwise_and(tf.range(16,dtype=tf.int32)[:,None]//(2**tf.range(4,dtype=tf.int32)[None,:]),1),tf.float32)
def test_contract_initial_function_and_params():
 s=verified_sources(); assert len(s)==20; p=experiment_protocol(s); assert p["parameter_count"]==EXPECTED_PARAMETER_COUNT and p["isolated_change"]["trainable_parameters_added"]==12 and p["apply_marshall_sign"] is False
 parent=VerticalWrapSpinHiddenNQS(2,8,101); parent.probability_head.kernel.assign(0.12*parent.probability_head.kernel); m=build_model(2,8,101); assert m.parameter_count==EXPECTED_PARAMETER_COUNT-(60_475-parent.parameter_count)
 for layer in (m.horizontal_probability_residual,m.vertical_probability_residual,m.wrap_probability_residual): np.testing.assert_array_equal(layer.kernel.numpy(),np.zeros((2,2),np.float32))
 st=states4(); a=parent.log_probsamps(st); b=m.log_probsamps(st); np.testing.assert_allclose(a[0].numpy(),b[0].numpy(),rtol=0.0,atol=0.0); np.testing.assert_allclose(a[1].numpy(),b[1].numpy(),rtol=0.0,atol=0.0)
def test_normalization_update_large():
 m=build_model(2,8,101); st=states4(); lp,lpsi=m.log_probsamps(st); np.testing.assert_allclose(tf.reduce_sum(tf.exp(lp)).numpy(),1.0,atol=1e-5); np.testing.assert_allclose(tf.math.real(lpsi).numpy(),0.5*lp.numpy(),atol=1e-6)
 opt=tf.keras.optimizers.Adam(5e-4); out=make_train_step(m,HeisenbergHamiltonian(2),opt,samples_per_step=4)(); assert all(np.all(np.isfinite(x.numpy())) for x in out); assert any(np.any(layer.kernel.numpy()!=0.0) for layer in (m.horizontal_probability_residual,m.vertical_probability_residual,m.wrap_probability_residual))
 large=m.log_probsamps(tf.zeros((20_000,4),tf.float32)); assert np.all(np.isfinite(large[0].numpy())) and np.all(np.isfinite(large[1].numpy()))
