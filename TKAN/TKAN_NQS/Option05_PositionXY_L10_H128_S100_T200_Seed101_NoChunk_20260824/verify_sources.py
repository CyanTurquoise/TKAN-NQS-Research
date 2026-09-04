"""Verify frozen dependencies and the former option-5 reference run."""

import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
OPTION_SOURCE = (
    PROJECT.parent / "SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101"
)
NO_CHUNK_SOURCE = (
    PROJECT.parent / "Option05_NoChunk_L10_H128_S100_T200_Seed101_20260822"
)
REFERENCE_RUN = (
    NO_CHUNK_SOURCE
    / "results/option05_no_chunk_seed101_20260822/option_05_wide_sine_no_chunk"
)

SOURCE_MANIFEST = {
    OPTION_SOURCE / "model.py": "62718326d926b8a4d0ac18d10d23f82313e4f7534ba7e8eacbbc1e6479d2c1e8",
    OPTION_SOURCE / "experimental_tkan.py": "1493c6d06c0fca75d5f54ce052468661591540fb5263b6fe540f048bc2cf949c",
    NO_CHUNK_SOURCE / "train.py": "8f132462fab4807f8d89840e9bcc0d6cc229d94492f6575ce7b96a549e9ad169",
    NO_CHUNK_SOURCE / "physics.py": "9d0ec0574343009f7d5b2b611c3260cebdf102ea903fe7dcfb174fa9aa9c560c",
    REFERENCE_RUN / "training.csv": "90f454f1fdeb5c1184e5363b7631bca053438bf9f268baf73bd2c9b2ea590f63",
    REFERENCE_RUN / "result.json": "c135bd506a153c6d6e1aa2f87261346b22b21977db8aa92a4c48c7f8526b3fe7",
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
