import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT.parents[3]
for path in (REPOSITORY, PROJECT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
