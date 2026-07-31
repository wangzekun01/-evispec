"""Verify the frozen external artifacts required by the EviSpec protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify EviSpec external-artifact checksums.")
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.tsv"))
    args = parser.parse_args()

    failures: list[str] = []
    with args.manifest.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            path = args.asset_root / row["relative_path"]
            if not path.is_file():
                failures.append(f"missing: {path}")
            elif sha256(path) != row["sha256"]:
                failures.append(f"checksum mismatch: {path}")
    if failures:
        raise SystemExit("\n".join(failures))
    print("All manifest assets match their frozen SHA-256 values.")


if __name__ == "__main__":
    main()
