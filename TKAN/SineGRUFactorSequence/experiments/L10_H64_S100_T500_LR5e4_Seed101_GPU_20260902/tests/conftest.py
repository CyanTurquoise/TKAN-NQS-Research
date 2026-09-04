import sys
from pathlib import Path


EXPERIMENT = Path(__file__).resolve().parents[1]
FACTOR_SEQUENCE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(EXPERIMENT))
sys.path.insert(0, str(FACTOR_SEQUENCE.parent))
