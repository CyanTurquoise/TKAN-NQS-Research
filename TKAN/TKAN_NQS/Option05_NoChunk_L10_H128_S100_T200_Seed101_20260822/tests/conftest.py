import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
SOURCE_EXPERIMENT = PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"

sys.path.insert(0, str(SOURCE_EXPERIMENT))
sys.path.insert(0, str(PROJECT))
