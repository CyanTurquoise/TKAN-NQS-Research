"""Causal vertical-wrap spin sharing the ordinary upper-spin branch maps."""

import random
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf


PROJECT=Path(__file__).resolve().parent
WINNER_SOURCE=PROJECT.parent/"Option05_RowTurnSpinReset_L10_H128_S100_T500_Seed101_NoChunk_20260826"
CELL_SOURCE=PROJECT.parent/"Option05_DirectionalVerticalSpinBranches_L10_H128_S100_T500_Seed101_NoChunk_20260825"
sys.path.insert(0,str(WINNER_SOURCE))
from row_turn_spin_model import RowTurnSpinResetNQS  # noqa: E402
sys.path.pop(0)
sys.path.insert(0,str(CELL_SOURCE))
from vertical_spin_branch_model import OPTION_CONFIGS, VerticalSpinBranchCell  # noqa: E402
sys.path.pop(0)


class TiedVerticalWrapSpinCell(VerticalSpinBranchCell):
    """Share each upper-spin map with a scaled first-row wrap spin."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.vertical_wrap_spin_scale=self.add_weight(
            name="vertical_wrap_spin_scale",shape=(len(self.branches),),initializer="ones"
        )

    def call(self,inputs,states,vertical_spin,boundary_spin,training=False):
        previous_hidden=states[0]; previous_cell=states[1]; previous_branch_states=states[2:]
        gates=tf.matmul(inputs,self.kernel)+tf.matmul(previous_hidden,self.recurrent_kernel)+self.bias
        input_logit,forget_logit,candidate_logit=tf.split(gates,3,axis=1)
        input_gate=tf.sigmoid(input_logit); forget_gate=tf.sigmoid(forget_logit)
        branch_outputs=[]; new_branch_states=[]
        for index,(branch,branch_state) in enumerate(zip(self.branches,previous_branch_states)):
            branch_input=tf.matmul(inputs,self.sub_tkan_recurrent_kernel_inputs[index])
            branch_input+=tf.matmul(branch_state,self.sub_tkan_recurrent_kernel_states[index])
            branch_input+=tf.matmul(previous_hidden,self.branch_hidden_context_kernel[index])
            tied_vertical_spin=vertical_spin+self.vertical_wrap_spin_scale[index]*boundary_spin
            branch_input+=tf.matmul(tied_vertical_spin,self.branch_vertical_spin_kernel[index])
            branch_output=branch(branch_input,training=training)
            output_coefficient,state_coefficient=tf.split(self.sub_tkan_kernel[index],2,axis=0)
            new_branch_states.append(output_coefficient*branch_output+state_coefficient*branch_state)
            branch_outputs.append(branch_output)
        flattened=tf.reshape(
            tf.transpose(tf.stack(branch_outputs,axis=0),perm=(1,0,2)),
            (tf.shape(inputs)[0],len(self.branches)*self.sub_kan_output_dim),
        )
        kan_logit=tf.matmul(flattened,self.aggregated_weight)+self.aggregated_bias
        output_gate=tf.sigmoid(kan_logit)
        candidate=tf.sigmoid(candidate_logit+self.candidate_kan_scale*kan_logit)
        cell_state=forget_gate*previous_cell+input_gate*candidate
        cell_state+=self.kan_cell_write_scale*input_gate*tf.tanh(kan_logit)
        hidden=output_gate*tf.tanh(cell_state)
        return hidden,[hidden,cell_state]+new_branch_states


class TiedVerticalWrapSpinNQS(RowTurnSpinResetNQS):
    """Cache first-row spins and reuse upper-spin branch maps on the final row."""

    def __init__(self,lattice_size,units=128,seed=101):
        tf.Module.__init__(self,name="option05_tied_vertical_wrap_spin")
        random.seed(seed); np.random.seed(seed); keras.utils.set_random_seed(seed)
        self.option_id=5; self.option_config=OPTION_CONFIGS[5]; self.units=units
        self.sub_kan_input_dim=4; self.sub_kan_output_dim=8; self.branch_specs=self.option_config["branch_specs"]
        self.cell=TiedVerticalWrapSpinCell(
            units=units,branch_specs=self.branch_specs,sub_kan_input_dim=4,sub_kan_output_dim=8,
            independent_projection_initializers=self.option_config["independent_projection_initializers"],
            seed=seed,name="tied_vertical_wrap_spin_cell",
        )
        self.probability_head=keras.layers.Dense(2,name="probability_head")
        self.phase_head=keras.layers.Dense(2,name="phase_head")
        zero=tf.zeros((1,2),tf.float32)
        self.cell(zero,self._zero_states(1),zero,zero,training=False)
        hidden=tf.zeros((1,units),tf.float32); self.probability_head(hidden); self.phase_head(hidden)
        self.set_lattice(lattice_size)

    def _zero_first_row_frontier(self,batch_size):
        frontier=tf.TensorArray(tf.float32,size=self.L,clear_after_read=False,element_shape=tf.TensorShape([None,2]))
        return frontier.unstack(tf.zeros((self.L,batch_size,2),tf.float32))

    def _boundary_spin(self,row,first_spin):
        return tf.where(tf.equal(row,self.L-1),first_spin,tf.zeros_like(first_spin))

    def sample(self,num_samples):
        previous_spin=tf.zeros((num_samples,2),tf.float32); states=self._zero_states(num_samples)
        hidden_frontier=self._zero_vertical_frontier(num_samples); spin_frontier=self._zero_spin_frontier(num_samples)
        first_frontier=self._zero_first_row_frontier(num_samples); sampled=tf.TensorArray(tf.float32,size=self.num_spins)
        def body(index,previous_spin,states,hidden_frontier,spin_frontier,first_frontier,sampled):
            x=self._physical_x(index); row=tf.math.floordiv(index,self.L)
            vertical_hidden=hidden_frontier.read(x); vertical_spin=spin_frontier.read(x); first_spin=first_frontier.read(x)
            hidden,new_states=self.cell(
                self._horizontal_spin(index,previous_spin),[states[0]+vertical_hidden,*states[1:]],
                vertical_spin,self._boundary_spin(row,first_spin),training=False,
            )
            hidden_frontier=hidden_frontier.write(x,hidden)
            spin=tf.reshape(tf.random.categorical(self._site_logits(hidden),1),(-1,)); current=tf.one_hot(spin,2,dtype=tf.float32)
            first_frontier=first_frontier.write(x,tf.where(tf.equal(row,0),current,first_spin))
            spin_frontier=spin_frontier.write(x,current); sampled=sampled.write(index,tf.cast(spin,tf.float32))
            return index+1,current,new_states,hidden_frontier,spin_frontier,first_frontier,sampled
        _,_,_,_,_,_,sampled=tf.while_loop(
            lambda index,*_:index<self.num_spins,body,
            (tf.constant(0),previous_spin,states,hidden_frontier,spin_frontier,first_frontier,sampled),
        )
        return tf.gather(tf.transpose(sampled.stack(),(1,0)),self.inverse_scan_indices,axis=1)

    def _raw_log_amplitudes(self,samples):
        samples=tf.cast(samples,tf.int32); snake=tf.gather(samples,self.scan_indices,axis=1); batch=tf.shape(samples)[0]
        previous_spin=tf.zeros((batch,2),tf.float32); states=self._zero_states(batch)
        hidden_frontier=self._zero_vertical_frontier(batch); spin_frontier=self._zero_spin_frontier(batch)
        first_frontier=self._zero_first_row_frontier(batch); logp=tf.zeros((batch,),tf.float32); phase=tf.zeros((batch,),tf.float32)
        def body(index,previous_spin,states,hidden_frontier,spin_frontier,first_frontier,logp,phase):
            x=self._physical_x(index); row=tf.math.floordiv(index,self.L)
            vertical_hidden=hidden_frontier.read(x); vertical_spin=spin_frontier.read(x); first_spin=first_frontier.read(x)
            hidden,new_states=self.cell(
                self._horizontal_spin(index,previous_spin),[states[0]+vertical_hidden,*states[1:]],
                vertical_spin,self._boundary_spin(row,first_spin),training=False,
            )
            hidden_frontier=hidden_frontier.write(x,hidden); spin=snake[:,index]
            logp+=tf.gather(tf.nn.log_softmax(self._site_logits(hidden),axis=1),spin,batch_dims=1)
            phase+=tf.gather(self._site_phases(hidden),spin,batch_dims=1)
            current=tf.one_hot(spin,2,dtype=tf.float32)
            first_frontier=first_frontier.write(x,tf.where(tf.equal(row,0),current,first_spin))
            spin_frontier=spin_frontier.write(x,current)
            return index+1,current,new_states,hidden_frontier,spin_frontier,first_frontier,logp,phase
        _,_,_,_,_,_,logp,phase=tf.while_loop(
            lambda index,*_:index<self.num_spins,body,
            (tf.constant(0),previous_spin,states,hidden_frontier,spin_frontier,first_frontier,logp,phase),
        )
        return logp,phase


def build_model(lattice_size=10,units=128,seed=101):
    return TiedVerticalWrapSpinNQS(lattice_size,units,seed)
