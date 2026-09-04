"""Verify immutable local inputs and the pinned EKAN source metadata."""

import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
REPOSITORY_ROOT = PROJECT.parents[2]
SOURCE_MANIFEST_PATH = PROJECT / "source_manifest.json"
EXPECTED_ARXIV_ID = "2410.00435v4"
EXPECTED_EKAN_COMMIT = "5608595e771131375499787d5d35533a1778e69a"
EXPECTED_EKAN_HASHES = {
    "EKAN.py": "065ff0b4bba5de75b401b6bcc047d6c60f4454af5d4f97b9a17519f837a899e7",
    "EKANLayer.py": "ea04324b233837e7576c5c4882d11d1f76106b6332575a564d57af5bdfd1a111",
    "groups.py": "9a0cc7ceab2715d74998fe7611282227b4a79385e63c7abf716010ed3e93b38a",
    "representation.py": "5e4b624b18d65a608908f0754a1262436215d5f6e28422ea8dae5af06ad1f583",
    "spline.py": "cb3755335b21a408d02663ae12d7bf9ba43e43c0b65991b13229c7a34cdd7da3",
}
ISOLATED_IMPLEMENTATION_HASHES = {
    "ekan_tf.py": "f8ef1fa4a338a88becd629be011f9797d40eb5ef8c4ec4677bb0f5b12264c744",
    "z2_ekan.py": "50408b2b64d9dfe7bc4642a03b47ec1adcf017760db4783c2e7615b28e40d4a5",
    "export_pytorch_reference.py": "28a381f6455e2c1fd3c26ef2e3046d6f75ba7fad3e44c033053e62e5dd6f7abe",
    "reference-fixtures/pytorch_ekan_reference.npz": "c67bfce60a35cbde4d7ddd5f470bfd6b28e1f7d85c20a69cc68141d5e06bdf33",
    "model.py": "298fa247db693764aa5cb83e7082e017c7b87489582482b2fd9f9c2ae199728e",
    "physics.py": "f512d3c2eecf760e06017b1aeeb463db4d450fc796a08caac71df197b935fde7",
    "protocol.py": "8b039727e8f8bcb3e1c61253001b8df64489b84f2f3fb30e523486197539f934",
    "train.py": "27c010418a2ad8c7cc2d921e04ce0e9b452bd129d3b28884059c6782b6e32d9b",
    "run_experiment.py": "c47f67a4d19f5099829a894b983b0dff5168b508c37eb187f2414c65646ec8e5",
    "analyze_results.py": "390ceda3be84f2ade3da5092107d05c61aa1f66dc96a88e7b44148aac4a3f1e1",
    "scripts/run_all_serial.sh": "9046997d0e202bcbc87e78996c0f69d007241aee4ca3af6d1958bc1f54cf9237",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_source_manifest():
    manifest = json.loads(SOURCE_MANIFEST_PATH.read_text())
    assert manifest["paper"]["arxiv_id"] == EXPECTED_ARXIV_ID
    official = manifest["official_implementation"]
    assert official["commit"] == EXPECTED_EKAN_COMMIT
    assert official["files"] == EXPECTED_EKAN_HASHES

    verified_local_files = {}
    local_groups = (
        manifest["locked_option05_sources"],
        {
            key: value
            for key, value in manifest["local_z2_reference"].items()
            if key != "scope"
        },
    )
    for sources in local_groups:
        for relative_path, expected_hash in sources.items():
            path = REPOSITORY_ROOT / relative_path
            actual_hash = sha256(path)
            assert actual_hash == expected_hash, relative_path
            verified_local_files[relative_path] = actual_hash

    verified_isolated_files = {}
    for relative_path, expected_hash in ISOLATED_IMPLEMENTATION_HASHES.items():
        actual_hash = sha256(PROJECT / relative_path)
        assert actual_hash == expected_hash, relative_path
        verified_isolated_files[relative_path] = actual_hash

    return {
        "source_manifest_sha256": sha256(SOURCE_MANIFEST_PATH),
        "paper": manifest["paper"],
        "official_implementation": official,
        "verified_local_files": verified_local_files,
        "verified_isolated_files": verified_isolated_files,
    }


def main():
    verified = verified_source_manifest()
    print(json.dumps(verified, indent=2, sort_keys=True))
    print(
        "SOURCE_VERSIONS_VERIFIED "
        f"inputs={len(verified['verified_local_files'])} "
        f"isolated={len(verified['verified_isolated_files'])} "
        f"commit={verified['official_implementation']['commit']}"
    )


if __name__ == "__main__":
    main()
