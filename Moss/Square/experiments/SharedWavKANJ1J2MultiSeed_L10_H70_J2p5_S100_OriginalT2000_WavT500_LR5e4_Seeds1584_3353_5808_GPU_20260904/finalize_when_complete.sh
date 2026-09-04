#!/bin/sh
set -eu

run_root=results/moss_shared_wavkan_j1j2_multiseed_20260904

while [ ! -f "$run_root/launcher_timing.json" ]; do
  sleep 60
done

/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B -c \
  'import json, pathlib; p=json.loads(pathlib.Path("results/moss_shared_wavkan_j1j2_multiseed_20260904/launcher_timing.json").read_text()); assert len(p["runs"]) == 12; assert all(r["completed"] for r in p["runs"])'

export MPLCONFIGDIR=/tmp/moss-j1j2-multiseed-analysis
export PYTHONDONTWRITEBYTECODE=1

exec /path/to/TKAN/TKAN/Env/MossTF217/bin/python -u -B \
  analyze_results.py \
  --run-root "$run_root"
