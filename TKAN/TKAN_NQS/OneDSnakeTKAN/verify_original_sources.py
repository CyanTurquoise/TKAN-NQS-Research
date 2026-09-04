"""Verify that every authoritative source file remains byte-identical."""

import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[3]
EXPECTED = json.loads((Path(__file__).parent / "original_source_hashes.json").read_text())
SOURCE_MANIFEST = Path(__file__).parent / "all_old_source_hashes.sha256"


def main():
    for relative_path, expected in EXPECTED.items():
        actual = hashlib.sha256((PROJECT / relative_path).read_bytes()).hexdigest()
        assert actual == expected, relative_path
    source_entries = []
    for line in SOURCE_MANIFEST.read_text().splitlines():
        expected, relative_path = line.split("  ", 1)
        actual = hashlib.sha256((PROJECT / relative_path).read_bytes()).hexdigest()
        assert actual == expected, relative_path
        source_entries.append(relative_path)
    print(
        f"ORIGINAL_SOURCES_UNCHANGED authoritative={len(EXPECTED)} "
        f"source_tree_files={len(source_entries)}"
    )


if __name__ == "__main__":
    main()
