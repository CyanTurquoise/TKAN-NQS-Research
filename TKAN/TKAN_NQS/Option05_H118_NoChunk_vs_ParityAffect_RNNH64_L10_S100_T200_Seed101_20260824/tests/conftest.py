import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parents[2]
TKAN_SOURCE = PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"

sys.path.insert(0, str(TKAN_SOURCE))
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(PROJECT))
