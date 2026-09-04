"""Verify the frozen option-5 implementation and comparison artifacts."""

import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
SOURCE_EXPERIMENT = PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"

SOURCE_MANIFEST = {
    SOURCE_EXPERIMENT / "model.py": "62718326d926b8a4d0ac18d10d23f82313e4f7534ba7e8eacbbc1e6479d2c1e8",
    SOURCE_EXPERIMENT / "experimental_tkan.py": "1493c6d06c0fca75d5f54ce052468661591540fb5263b6fe540f048bc2cf949c",
    SOURCE_EXPERIMENT / "results/l10_h128_s100_t200_seed101_20260820/option_05_wide_sine/training.csv": "a74af770bf280253f475645864bfad2b52f0c9f1b5b6f4f6de8fa22c5ef14d7c",
    SOURCE_EXPERIMENT / "results/l10_h128_s100_t200_seed101_20260820/option_05_wide_sine/result.json": "514e9b9dbcc5e8f5d6ee06541e464ec50f785033be480d34082af12e8bedf942",
}


def verified_source_manifest():
    verified = {}
    for path, expected in SOURCE_MANIFEST.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, str(path)
        verified[str(path.relative_to(PROJECT.parents[2]))] = actual
    return verified


def main():
    verified = verified_source_manifest()
    print(json.dumps(verified, indent=2, sort_keys=True))
    print(f"SOURCE_VERSIONS_VERIFIED files={len(verified)}")


if __name__ == "__main__":
    main()
