#!/bin/sh

WORKSPACE=/path/to/UHFRNN/parityAffect
RUN_ROOT=$WORKSPACE/RNN_PINN_J1J2_PhysicsOnly_PyTorch/results/l8_1000_comparison/20260812_seed991
BASELINE_OUTPUT=$RUN_ROOT/baseline
PINN_OUTPUT=$RUN_ROOT/pinn

mkdir -p "$BASELINE_OUTPUT" "$PINN_OUTPUT"

tmux new-session -d -s l8cmp_base_20260812 \
  "cd '$WORKSPACE' && env CUDA_VISIBLE_DEVICES=0 /path/to/envLists/TF/bin/python -B -u run_experiment.py --arms baseline --seeds 991 --sizes 8 --steps 1000 --units 128 --adapter-hidden 139 --residual-init 0.001 --samples 100 --energy-sample-chunk 10 --bond-chunk 32 --learning-rate 0.00005 --eval-samples 10000 --print-every 10 --output '$BASELINE_OUTPUT' > '$BASELINE_OUTPUT/run.log' 2>&1; echo \$? > '$BASELINE_OUTPUT/exit_code'"

tmux new-session -d -s l8cmp_pinn_20260812 \
  "cd '$WORKSPACE' && env CUDA_VISIBLE_DEVICES=1 /path/to/envLists/TorchPINN/bin/python -B -u RNN_PINN_J1J2_PhysicsOnly_PyTorch/run_experiment.py --lattice-size 8 --steps 1000 --units 128 --coupling-context 16 --residual-init 0.001 --seed 991 --samples 100 --energy-sample-chunk 100 --bond-chunk 32 --couplings 0.0 0.5 --variance-weight 0.01 --gradient-weight 0.001 --learning-rate 0.00005 --eval-samples 10000 --eval-chunk 100 --print-every 10 --device cuda --initialization '$WORKSPACE/RNN_PINN_J1J2_PhysicsOnly_PyTorch/tf_initialization_seed991.npz' --output '$PINN_OUTPUT' > '$PINN_OUTPUT/run.log' 2>&1; echo \$? > '$PINN_OUTPUT/exit_code'"

echo "baseline_session=l8cmp_base_20260812"
echo "pinn_session=l8cmp_pinn_20260812"
echo "run_root=$RUN_ROOT"
