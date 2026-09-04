"""Verify every external input and isolated training file."""

import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
REPOSITORY_ROOT = PROJECT.parents[2]
SOURCE_MANIFEST_PATH = PROJECT / "source_manifest.json"
EXPECTED_ARXIV_ID = "2410.00435v4"
EXPECTED_EKAN_COMMIT = "5608595e771131375499787d5d35533a1778e69a"
EXPECTED_EXTERNAL_INPUTS = {
    "TKAN/TKAN_NQS/OneDSnakeTKAN/model.py": (
        "5feadae5d227e17731b59660d031bf99bfa6d54e38be0092562d4e081bbdc359"
    ),
    "TKAN/OriginalModel/tkan/__init__.py": (
        "73d89e363d211f7b241483ab397c07e16a9f41d956d19e5119a75e96092ed716"
    ),
    "TKAN/OriginalModel/tkan/tkan.py": (
        "91117202c836552eb6393f56e6c496d42b0ec492e1cc1c3770e642de47516316"
    ),
    "TKAN/Env/TKANQS/lib/python3.12/site-packages/keras_efficient_kan/__init__.py": (
        "19e033ff20fc5c33e8806ced04eacb7d9d1487f1c606c40f36ac8967ae3f5e1f"
    ),
    "TKAN/Env/TKANQS/lib/python3.12/site-packages/keras_efficient_kan/kan.py": (
        "af8a42bc137441184b367b783609a3fd065d101fe6f191f5a3e73ad00a42f69e"
    ),
    (
        "TKAN/TKAN_NQS/EKAN_Z2_Option05_NoChunk_"
        "L10_H128_S100_T200_Seeds101_103_20260824/ekan_tf.py"
    ): "f8ef1fa4a338a88becd629be011f9797d40eb5ef8c4ec4677bb0f5b12264c744",
    (
        "TKAN/TKAN_NQS/EKAN_Z2_Option05_NoChunk_"
        "L10_H128_S100_T200_Seeds101_103_20260824/z2_ekan.py"
    ): "50408b2b64d9dfe7bc4642a03b47ec1adcf017760db4783c2e7615b28e40d4a5",
}
EXPECTED_ISOLATED_RUNTIME_FILES = {
    "analyze_results.py": (
        "50a2534906e2f4316561aac61f2ae39602ea1130aeb8ef0593cacc96ccec9b70"
    ),
    "ablation_model.py": (
        "60405ebb8acf234642edf028089c0a0d1c5021f4d97406ea4f94116e41cb3367"
    ),
    "physics.py": (
        "aa648758a464131274b031e9d284382f5b17b4d38611e12a7e48401bcb93c791"
    ),
    "protocol.py": (
        "22954193403c3772a0cc2c4e4101c1fe5f92f3e1ca9f5a87b8ad59d510e1a033"
    ),
    "run_experiment.py": (
        "5240696bbce26cb9d00c3ca821512a98c52da689d71e77fee0126b40ad46d122"
    ),
    "train.py": (
        "22adf9a5b7f9429ddea9706183b7b18bc4915367f19db4aed0f26cca265b69cf"
    ),
    "scripts/run_all_serial.sh": (
        "165028a1c22cc3c7112cd8f9cb7e00d9750b42fb8abe608ed17b44024c512285"
    ),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_source_manifest():
    manifest = json.loads(SOURCE_MANIFEST_PATH.read_text())
    assert manifest["paper"]["arxiv_id"] == EXPECTED_ARXIV_ID
    assert (
        manifest["official_implementation"]["commit"]
        == EXPECTED_EKAN_COMMIT
    )
    assert manifest["external_inputs"] == EXPECTED_EXTERNAL_INPUTS
    assert (
        manifest["isolated_runtime_files"]
        == EXPECTED_ISOLATED_RUNTIME_FILES
    )

    verified_external_inputs = {}
    for relative_path, expected_hash in EXPECTED_EXTERNAL_INPUTS.items():
        actual_hash = sha256(REPOSITORY_ROOT / relative_path)
        assert actual_hash == expected_hash, relative_path
        verified_external_inputs[relative_path] = actual_hash

    verified_isolated_runtime_files = {}
    for relative_path, expected_hash in EXPECTED_ISOLATED_RUNTIME_FILES.items():
        actual_hash = sha256(PROJECT / relative_path)
        assert actual_hash == expected_hash, relative_path
        verified_isolated_runtime_files[relative_path] = actual_hash

    return {
        "source_manifest_sha256": sha256(SOURCE_MANIFEST_PATH),
        "paper": manifest["paper"],
        "official_implementation": manifest["official_implementation"],
        "verified_external_inputs": verified_external_inputs,
        "verified_isolated_runtime_files": verified_isolated_runtime_files,
    }


def main():
    verified = verified_source_manifest()
    print(json.dumps(verified, indent=2, sort_keys=True))
    print(
        "SOURCE_VERSIONS_VERIFIED "
        f"external={len(verified['verified_external_inputs'])} "
        f"isolated={len(verified['verified_isolated_runtime_files'])} "
        f"commit={verified['official_implementation']['commit']}"
    )


if __name__ == "__main__":
    main()
