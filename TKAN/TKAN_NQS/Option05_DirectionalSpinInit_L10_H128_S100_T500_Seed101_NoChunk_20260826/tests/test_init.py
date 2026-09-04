import numpy as np
import tensorflow as tf
from init_models import ARM_STDS,build_model
from protocol import EXPECTED_PARAMETER_COUNT,experiment_protocol
from run_arm import HeisenbergHamiltonian,make_train_step,verified_sources

def test_contract_determinism_and_std():
 sources=verified_sources(); assert len(sources)==20
 for arm,std in ARM_STDS.items():
  p=experiment_protocol(arm,sources); assert p["parameter_count"]==EXPECTED_PARAMETER_COUNT and p["isolated_change"]["stddev"]==std and p["apply_marshall_sign"] is False
  assert build_model(arm).parameter_count==EXPECTED_PARAMETER_COUNT
  a=build_model(arm,2,8,101); b=build_model(arm,2,8,101)
  np.testing.assert_array_equal(a.cell.branch_vertical_spin_kernel.numpy(),b.cell.branch_vertical_spin_kernel.numpy()); np.testing.assert_array_equal(a.cell.branch_boundary_spin_kernel.numpy(),b.cell.branch_boundary_spin_kernel.numpy())
  assert np.any(a.cell.branch_vertical_spin_kernel.numpy()!=0.0) and np.any(a.cell.branch_boundary_spin_kernel.numpy()!=0.0)

def test_normalization_update_large_scoring():
 states=tf.cast(tf.bitwise.bitwise_and(tf.range(16,dtype=tf.int32)[:,None]//(2**tf.range(4,dtype=tf.int32)[None,:]),1),tf.float32)
 for arm in ARM_STDS:
  m=build_model(arm,2,8,101); lp,lpsi=m.log_probsamps(states); np.testing.assert_allclose(tf.reduce_sum(tf.exp(lp)).numpy(),1.0,atol=1e-5); np.testing.assert_allclose(tf.math.real(lpsi).numpy(),0.5*lp.numpy(),atol=1e-6)
  opt=tf.keras.optimizers.Adam(5e-4); out=make_train_step(m,HeisenbergHamiltonian(2),opt,samples_per_step=4)(); assert all(np.all(np.isfinite(x.numpy())) for x in out)
  large=m.log_probsamps(tf.zeros((20_000,4),tf.float32)); assert np.all(np.isfinite(large[0].numpy())) and np.all(np.isfinite(large[1].numpy()))
