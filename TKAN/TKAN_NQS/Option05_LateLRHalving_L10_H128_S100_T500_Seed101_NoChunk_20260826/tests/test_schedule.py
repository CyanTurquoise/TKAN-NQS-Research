import inspect
import numpy as np
from protocol import EXPECTED_PARAMETER_COUNT,experiment_protocol
from run_arm import verified_sources
from schedule_model import ARM_HALVING_STEPS,build_model

def test_protocol_model_and_runner_schedule():
 sources=verified_sources(); assert len(sources)==20
 for arm,step in ARM_HALVING_STEPS.items():
  p=experiment_protocol(arm,sources); assert p["parameter_count"]==EXPECTED_PARAMETER_COUNT and p["isolated_change"]["halving_after_step"]==step
  assert p["learning_rate"]==5e-4 and p["reduced_learning_rate"]==2.5e-4 and p["apply_marshall_sign"] is False and p["chunking"] is False
  assert build_model(arm).parameter_count==EXPECTED_PARAMETER_COUNT
 source=inspect.getsource(__import__("run_arm"))
 assert "step == ARM_MODELS[args.arm] + 1" in source
 assert "optimizer.learning_rate.assign(REDUCED_LEARNING_RATE)" in source
