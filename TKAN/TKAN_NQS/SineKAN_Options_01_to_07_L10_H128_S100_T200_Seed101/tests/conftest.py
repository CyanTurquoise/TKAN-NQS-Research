import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parents[2]

sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(PROJECT))
