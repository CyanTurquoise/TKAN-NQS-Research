"""Verify the exact source dependencies used by the seven option runs."""

import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]

SOURCE_MANIFEST = {
    "parityAffect/model.py": {
        "sha256": "61a75df391773184b4ab67d759cb10a74900c553f4d272ba6f234e4abacb3896",
        "role": "recorded_original_parityaffect_model_interface",
    },
    "parityAffect/physics.py": {
        "sha256": "951afdddc79e64f5e2639c2ccaa78582f241af50d46d01dd05491eec1f479683",
        "role": "recorded_original_parityaffect_heisenberg_path",
    },
    "parityAffect/train.py": {
        "sha256": "8e4b9d4ddbd95ce879c1eeaec8069f81a8adf984c81d90363aed07f3ea498e40",
        "role": "recorded_original_parityaffect_vmc_path",
    },
    "TKAN/OriginalModel/tkan/tkan.py": {
        "sha256": "91117202c836552eb6393f56e6c496d42b0ec492e1cc1c3770e642de47516316",
        "role": "current_corrected_multibranch_tkan_dependency",
        "provenance": "current corrected project source; no pristine-upstream claim",
    },
}


def verified_source_manifest():
    verified = {}
    for relative_path, record in SOURCE_MANIFEST.items():
        actual = hashlib.sha256((WORKSPACE / relative_path).read_bytes()).hexdigest()
        assert actual == record["sha256"], relative_path
        verified[relative_path] = dict(record)
    return verified


def main():
    manifest = verified_source_manifest()
    print(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"SOURCE_VERSIONS_VERIFIED files={len(manifest)}")


if __name__ == "__main__":
    main()
