import numpy as np
import tensorflow as tf
from rank1_model import MainVerticalHiddenRank1NQS,build_model
from protocol import EXPECTED_PARAMETER_COUNT,experiment_protocol
from run_experiment import HeisenbergHamiltonian,make_train_step,verified_sources

def states4(): return tf.cast(tf.bitwise.bitwise_and(tf.range(16,dtype=tf.int32)[:,None]//(2**tf.range(4,dtype=tf.int32)[None,:]),1),tf.float32)
def test_contract_initial_exact_and_factors():
 s=verified_sources(); assert len(s)==20; p=experiment_protocol(s); assert p["parameter_count"]==EXPECTED_PARAMETER_COUNT and p["isolated_change"]["trainable_parameters_added"]==512 and p["apply_marshall_sign"] is False
 m=build_model(); assert m.parameter_count==EXPECTED_PARAMETER_COUNT; assert tuple(m.cell.main_vertical_hidden_left.shape)==(128,1) and tuple(m.cell.main_vertical_hidden_right.shape)==(1,384); np.testing.assert_array_equal(m.cell.main_vertical_hidden_right.numpy(),np.zeros((1,384),np.float32)); assert np.any(m.cell.main_vertical_hidden_left.numpy()!=0.0)
 small=MainVerticalHiddenRank1NQS(2,8,101); st=states4(); lp,lpsi=small.log_probsamps(st); np.testing.assert_allclose(tf.reduce_sum(tf.exp(lp)).numpy(),1.0,atol=1e-5); assert np.all(np.isfinite(lpsi.numpy()))
def test_update_activates_right_and_large_scoring():
 m=MainVerticalHiddenRank1NQS(2,8,101); right=m.cell.main_vertical_hidden_right; opt=tf.keras.optimizers.Adam(5e-4); out=make_train_step(m,HeisenbergHamiltonian(2),opt,samples_per_step=4)(); assert all(np.all(np.isfinite(x.numpy())) for x in out); assert np.any(right.numpy()!=0.0)
 large=m.log_probsamps(tf.zeros((20_000,4),tf.float32)); assert np.all(np.isfinite(large[0].numpy())) and np.all(np.isfinite(large[1].numpy()))
