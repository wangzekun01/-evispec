"""Install or verify the EviSpec v2 research inputs from the data-only ZIPs."""
import argparse
import csv
import hashlib
import lzma
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "EviSpec-data-v2.0.0/"


def matches(path, row):
    if not path.is_file() or path.stat().st_size != int(row["size"]):
        return False
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == row["sha256"]


def unpack(folder, target, row):
    with zipfile.ZipFile(folder / row["archive"]) as z:
        with z.open(PREFIX + row["member"]) as stream, target.open("xb") as out:
            if row["member"].endswith(".xz"):
                with lzma.LZMAFile(stream) as decoded:
                    shutil.copyfileobj(decoded, out)
            else:
                shutil.copyfileobj(stream, out)
    if not matches(target, row):
        raise ValueError("Checksum mismatch for " + row["relative_path"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    how = parser.add_mutually_exclusive_group(required=True)
    how.add_argument("--archives", type=Path, help="Folder containing all 16 ZIPs")
    how.add_argument("--check", action="store_true", help="Verify installed files only")
    args = parser.parse_args()
    root = args.data_root.resolve()
    with (ROOT / "data/inputs.tsv").open(encoding="utf-8", newline="") as f:
        entries = list(csv.DictReader(f, delimiter="\t"))
    pending = {}
    for row in entries:
        dest = root / row["relative_path"]
        if root not in dest.resolve().parents or dest.is_symlink():
            raise ValueError("Invalid output path: " + str(dest))
        if not matches(dest, row):
            if dest.exists() or args.check:
                raise SystemExit(f"Missing or inconsistent file: {dest}. Use a clean directory.")
            pending[dest] = row
    if pending:
        missing = {r["archive"] for r in pending.values()
                   if not (args.archives / r["archive"]).is_file()}
        if missing:
            raise SystemExit("Missing ZIPs: " + ", ".join(sorted(missing)))
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as work:
            for i, row in enumerate(pending.values()):
                unpack(args.archives, Path(work) / str(i), row)
            for i, dest in enumerate(pending):
                dest.parent.mkdir(parents=True, exist_ok=True)
                with (Path(work) / str(i)).open("rb") as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out)
    print(f"Verified {len(entries)} SHA-256 digests. Installed {len(pending)} files.")


if __name__ == "__main__":
    main()
