#!/bin/sh
set -eu

export TF_USE_LEGACY_KERAS=1
export CUDA_VISIBLE_DEVICES=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/tmp/moss-j1j2-multiseed-run

exec /path/to/TKAN/TKAN/Env/MossTF217/bin/python -u -B \
  run_all.py \
  --output-root results/moss_shared_wavkan_j1j2_multiseed_20260904
