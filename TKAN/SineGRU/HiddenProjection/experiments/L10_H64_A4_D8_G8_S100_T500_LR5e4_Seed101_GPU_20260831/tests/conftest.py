import sys
from pathlib import Path


EXPERIMENT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(EXPERIMENT))
sys.path.insert(0, str(SOURCE_ROOT))
