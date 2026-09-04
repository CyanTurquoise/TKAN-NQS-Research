"""Verify the source versions used by the matched comparison."""

import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[2]
EXPECTED = json.loads((PROJECT / "source_hashes.json").read_text())


def main():
    for relative_path, expected in EXPECTED.items():
        actual = hashlib.sha256((WORKSPACE / relative_path).read_bytes()).hexdigest()
        assert actual == expected, relative_path
    print(f"SOURCE_VERSIONS_VERIFIED files={len(EXPECTED)}")


if __name__ == "__main__":
    main()
