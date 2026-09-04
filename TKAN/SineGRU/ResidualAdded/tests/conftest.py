import sys
from pathlib import Path


SINEGRU = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SINEGRU.parent))
