import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
NO_CHUNK_SOURCE = (
    PROJECT.parent / "Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822"
)
sys.path.insert(0, str(PROJECT))
sys.path.insert(1, str(NO_CHUNK_SOURCE))
