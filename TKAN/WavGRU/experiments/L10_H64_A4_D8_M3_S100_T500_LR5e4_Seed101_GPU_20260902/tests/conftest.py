import sys
from pathlib import Path


EXPERIMENT = Path(__file__).resolve().parents[1]
WAVGRU = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(EXPERIMENT))
sys.path.insert(0, str(WAVGRU.parent))
