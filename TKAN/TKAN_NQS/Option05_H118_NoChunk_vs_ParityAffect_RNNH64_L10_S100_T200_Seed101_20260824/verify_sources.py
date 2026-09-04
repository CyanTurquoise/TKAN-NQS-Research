"""Verify frozen model and full-batch runtime sources."""

import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
TKAN_SOURCE = PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
FULL_BATCH_SOURCE = PROJECT.parent / "Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822"

SOURCE_MANIFEST = {
    WORKSPACE / "parityAffect/model.py": "61a75df391773184b4ab67d759cb10a74900c553f4d272ba6f234e4abacb3896",
    TKAN_SOURCE / "model.py": "62718326d926b8a4d0ac18d10d23f82313e4f7534ba7e8eacbbc1e6479d2c1e8",
    TKAN_SOURCE / "experimental_tkan.py": "1493c6d06c0fca75d5f54ce052468661591540fb5263b6fe540f048bc2cf949c",
    FULL_BATCH_SOURCE / "train.py": "8f132462fab4807f8d89840e9bcc0d6cc229d94492f6575ce7b96a549e9ad169",
    FULL_BATCH_SOURCE / "physics.py": "9d0ec0574343009f7d5b2b611c3260cebdf102ea903fe7dcfb174fa9aa9c560c",
}


def verified_source_manifest():
    verified = {}
    for path, expected in SOURCE_MANIFEST.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, str(path)
        verified[str(path.relative_to(WORKSPACE))] = actual
    return verified


def main():
    verified = verified_source_manifest()
    print(json.dumps(verified, indent=2, sort_keys=True))
    print(f"SOURCE_VERSIONS_VERIFIED files={len(verified)}")


if __name__ == "__main__":
    main()
