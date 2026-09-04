"""Best periodic TKAN plus causal local-spin probability residuals."""

import sys
from pathlib import Path

import keras
import tensorflow as tf

PROJECT=Path(__file__).resolve().parent
PARENT_SOURCE=PROJECT.parent/"Option05_VerticalWrapSpinHidden_L10_H128_S100_T500_Seed101_NoChunk_20260826"
sys.path.insert(0,str(PARENT_SOURCE))
from vertical_wrap_hidden_model import VerticalWrapSpinHiddenNQS  # noqa: E402
sys.path.pop(0)

class LocalProbabilityResidualNQS(VerticalWrapSpinHiddenNQS):
    def __init__(self,lattice_size,units=128,seed=101):
        super().__init__(lattice_size=lattice_size,units=units,seed=seed)
        self.probability_head.kernel.assign(0.12*self.probability_head.kernel)
        self.horizontal_probability_residual=keras.layers.Dense(2,use_bias=False,kernel_initializer="zeros",name="horizontal_probability_residual")
        self.vertical_probability_residual=keras.layers.Dense(2,use_bias=False,kernel_initializer="zeros",name="vertical_probability_residual")
        self.wrap_probability_residual=keras.layers.Dense(2,use_bias=False,kernel_initializer="zeros",name="wrap_probability_residual")
        zero=tf.zeros((1,2),tf.float32)
        self.horizontal_probability_residual(zero); self.vertical_probability_residual(zero); self.wrap_probability_residual(zero)

    @property
    def trainable_variables(self):
        return list(super().trainable_variables)+list(self.horizontal_probability_residual.trainable_variables)+list(self.vertical_probability_residual.trainable_variables)+list(self.wrap_probability_residual.trainable_variables)

    def _local_logits(self,hidden,horizontal_spin,vertical_spin,wrap_spin):
        return self._site_logits(hidden)+self.horizontal_probability_residual(horizontal_spin)+self.vertical_probability_residual(vertical_spin)+self.wrap_probability_residual(wrap_spin)

    def sample(self,num_samples):
        previous_spin=tf.zeros((num_samples,2),tf.float32); states=self._zero_states(num_samples)
        hidden_frontier=self._zero_vertical_frontier(num_samples); spin_frontier=self._zero_spin_frontier(num_samples)
        first_spin_frontier=self._zero_first_row_spin_frontier(num_samples); first_hidden_frontier=self._zero_first_row_hidden_frontier(num_samples)
        sampled=tf.TensorArray(tf.float32,size=self.num_spins)
        def body(index,previous_spin,states,hidden_frontier,spin_frontier,first_spin_frontier,first_hidden_frontier,sampled):
            x=self._physical_x(index); row=tf.math.floordiv(index,self.L)
            horizontal_spin=self._horizontal_spin(index,previous_spin); vertical_hidden=hidden_frontier.read(x); vertical_spin=spin_frontier.read(x)
            first_spin=first_spin_frontier.read(x); first_hidden=first_hidden_frontier.read(x)
            wrap_spin=self._vertical_boundary_value(row,first_spin); wrap_hidden=self._vertical_boundary_value(row,first_hidden)
            hidden,new_states=self.cell(horizontal_spin,[states[0]+vertical_hidden,*states[1:]],vertical_spin,wrap_spin,wrap_hidden,training=False)
            hidden_frontier=hidden_frontier.write(x,hidden)
            spin=tf.reshape(tf.random.categorical(self._local_logits(hidden,horizontal_spin,vertical_spin,wrap_spin),1),(-1,)); current=tf.one_hot(spin,2,dtype=tf.float32)
            first_spin_frontier=first_spin_frontier.write(x,tf.where(tf.equal(row,0),current,first_spin)); first_hidden_frontier=first_hidden_frontier.write(x,tf.where(tf.equal(row,0),hidden,first_hidden))
            spin_frontier=spin_frontier.write(x,current); sampled=sampled.write(index,tf.cast(spin,tf.float32))
            return index+1,current,new_states,hidden_frontier,spin_frontier,first_spin_frontier,first_hidden_frontier,sampled
        _,_,_,_,_,_,_,sampled=tf.while_loop(lambda index,*_:index<self.num_spins,body,(tf.constant(0),previous_spin,states,hidden_frontier,spin_frontier,first_spin_frontier,first_hidden_frontier,sampled))
        return tf.gather(tf.transpose(sampled.stack(),(1,0)),self.inverse_scan_indices,axis=1)

    def _raw_log_amplitudes(self,samples):
        samples=tf.cast(samples,tf.int32); snake=tf.gather(samples,self.scan_indices,axis=1); batch=tf.shape(samples)[0]
        previous_spin=tf.zeros((batch,2),tf.float32); states=self._zero_states(batch)
        hidden_frontier=self._zero_vertical_frontier(batch); spin_frontier=self._zero_spin_frontier(batch)
        first_spin_frontier=self._zero_first_row_spin_frontier(batch); first_hidden_frontier=self._zero_first_row_hidden_frontier(batch)
        logp=tf.zeros((batch,),tf.float32); phase=tf.zeros((batch,),tf.float32)
        def body(index,previous_spin,states,hidden_frontier,spin_frontier,first_spin_frontier,first_hidden_frontier,logp,phase):
            x=self._physical_x(index); row=tf.math.floordiv(index,self.L)
            horizontal_spin=self._horizontal_spin(index,previous_spin); vertical_hidden=hidden_frontier.read(x); vertical_spin=spin_frontier.read(x)
            first_spin=first_spin_frontier.read(x); first_hidden=first_hidden_frontier.read(x)
            wrap_spin=self._vertical_boundary_value(row,first_spin); wrap_hidden=self._vertical_boundary_value(row,first_hidden)
            hidden,new_states=self.cell(horizontal_spin,[states[0]+vertical_hidden,*states[1:]],vertical_spin,wrap_spin,wrap_hidden,training=False)
            hidden_frontier=hidden_frontier.write(x,hidden); spin=snake[:,index]
            logp+=tf.gather(tf.nn.log_softmax(self._local_logits(hidden,horizontal_spin,vertical_spin,wrap_spin),axis=1),spin,batch_dims=1); phase+=tf.gather(self._site_phases(hidden),spin,batch_dims=1)
            current=tf.one_hot(spin,2,dtype=tf.float32); first_spin_frontier=first_spin_frontier.write(x,tf.where(tf.equal(row,0),current,first_spin)); first_hidden_frontier=first_hidden_frontier.write(x,tf.where(tf.equal(row,0),hidden,first_hidden)); spin_frontier=spin_frontier.write(x,current)
            return index+1,current,new_states,hidden_frontier,spin_frontier,first_spin_frontier,first_hidden_frontier,logp,phase
        _,_,_,_,_,_,_,logp,phase=tf.while_loop(lambda index,*_:index<self.num_spins,body,(tf.constant(0),previous_spin,states,hidden_frontier,spin_frontier,first_spin_frontier,first_hidden_frontier,logp,phase))
        return logp,phase

def build_model(lattice_size=10,units=128,seed=101): return LocalProbabilityResidualNQS(lattice_size,units,seed)
