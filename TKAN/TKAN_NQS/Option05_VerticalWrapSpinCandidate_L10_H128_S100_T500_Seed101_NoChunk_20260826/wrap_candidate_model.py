"""Vertical-wrap-spin winner with a boundary-spin candidate map."""

import random
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

PROJECT=Path(__file__).resolve().parent
PARENT_SOURCE=PROJECT.parent/"Option05_CausalPeriodicSpinPaths_L10_H128_S100_T500_Seed101_NoChunk_20260826"
sys.path.insert(0,str(PARENT_SOURCE))
from periodic_spin_models import OPTION_CONFIGS,PeriodicBoundarySpinBranchCell,VerticalWrapSpinNQS  # noqa: E402
sys.path.pop(0)


class VerticalWrapSpinCandidateCell(PeriodicBoundarySpinBranchCell):
    """Add a zero-delta periodic-wrap spin map only to candidate content."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.boundary_spin_candidate_kernel=self.add_weight(
            name="boundary_spin_candidate_kernel",shape=(2,self.units),initializer="zeros"
        )

    def call(self,inputs,states,vertical_spin,boundary_spin,training=False):
        previous_hidden=states[0]; previous_cell=states[1]; previous_branch_states=states[2:]
        gates=tf.matmul(inputs,self.kernel)+tf.matmul(previous_hidden,self.recurrent_kernel)+self.bias
        input_logit,forget_logit,candidate_logit=tf.split(gates,3,axis=1)
        input_gate=tf.sigmoid(input_logit); forget_gate=tf.sigmoid(forget_logit)
        candidate_logit+=tf.matmul(boundary_spin,self.boundary_spin_candidate_kernel)
        branch_outputs=[]; new_branch_states=[]
        for index,(branch,branch_state) in enumerate(zip(self.branches,previous_branch_states)):
            branch_input=tf.matmul(inputs,self.sub_tkan_recurrent_kernel_inputs[index])
            branch_input+=tf.matmul(branch_state,self.sub_tkan_recurrent_kernel_states[index])
            branch_input+=tf.matmul(previous_hidden,self.branch_hidden_context_kernel[index])
            branch_input+=tf.matmul(vertical_spin,self.branch_vertical_spin_kernel[index])
            branch_input+=tf.matmul(boundary_spin,self.branch_boundary_spin_kernel[index])
            branch_output=branch(branch_input,training=training)
            output_coefficient,state_coefficient=tf.split(self.sub_tkan_kernel[index],2,axis=0)
            new_branch_states.append(output_coefficient*branch_output+state_coefficient*branch_state)
            branch_outputs.append(branch_output)
        flattened=tf.reshape(tf.transpose(tf.stack(branch_outputs,axis=0),perm=(1,0,2)),(tf.shape(inputs)[0],len(self.branches)*self.sub_kan_output_dim))
        kan_logit=tf.matmul(flattened,self.aggregated_weight)+self.aggregated_bias
        output_gate=tf.sigmoid(kan_logit); candidate=tf.sigmoid(candidate_logit+self.candidate_kan_scale*kan_logit)
        cell_state=forget_gate*previous_cell+input_gate*candidate
        cell_state+=self.kan_cell_write_scale*input_gate*tf.tanh(kan_logit)
        hidden=output_gate*tf.tanh(cell_state)
        return hidden,[hidden,cell_state]+new_branch_states


class VerticalWrapSpinCandidateNQS(VerticalWrapSpinNQS):
    """Keep winning traversal and add boundary spin to candidate content."""

    def __init__(self,lattice_size,units=128,seed=101):
        tf.Module.__init__(self,name="option05_vertical_wrap_spin_candidate")
        random.seed(seed); np.random.seed(seed); keras.utils.set_random_seed(seed)
        self.option_id=5; self.option_config=OPTION_CONFIGS[5]; self.units=units
        self.sub_kan_input_dim=4; self.sub_kan_output_dim=8; self.branch_specs=self.option_config["branch_specs"]
        self.cell=VerticalWrapSpinCandidateCell(
            units=units,branch_specs=self.branch_specs,sub_kan_input_dim=4,sub_kan_output_dim=8,
            independent_projection_initializers=self.option_config["independent_projection_initializers"],
            seed=seed,name="vertical_wrap_spin_candidate_cell",
        )
        self.probability_head=keras.layers.Dense(2,name="probability_head"); self.phase_head=keras.layers.Dense(2,name="phase_head")
        zero=tf.zeros((1,2),tf.float32); self.cell(zero,self._zero_states(1),zero,zero,training=False)
        hidden=tf.zeros((1,units),tf.float32); self.probability_head(hidden); self.phase_head(hidden)
        self.set_lattice(lattice_size)


def build_model(lattice_size=10,units=128,seed=101):
    return VerticalWrapSpinCandidateNQS(lattice_size,units,seed)
