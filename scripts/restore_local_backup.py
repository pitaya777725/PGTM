"""Verify or restore the content-addressed local backup using only Python stdlib."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile


def safe_path(root, relative):
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or "\\" in relative or ":" in relative:
        raise ValueError("Unsafe manifest path: " + relative)
    target = root.joinpath(*path.parts).resolve()
    target.relative_to(root)
    return target


def digest(stream):
    result = hashlib.sha256()
    size = 0
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(block)
        size += len(block)
    return result.hexdigest(), size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify all saved file contents")
    parser.add_argument("--output", type=Path, help="Restore packed files into this directory")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    manifest = json.loads((repo / "backup/manifest.json").read_text(encoding="utf-8"))
    entries = manifest["files"]
    packed = [entry for entry in entries if entry["storage"] == "gzip"]
    print(f"Direct files: {len(entries) - len(packed)}; packed files: {len(packed)}")
    print(f"Excluded files: {len(manifest['excluded'])}; see backup/README.md")
    if not args.verify and args.output is None:
        parser.print_help()
        return
    if args.verify:
        checked = set()
        for entry in entries:
            key = (entry["storage"], entry.get("object", entry["path"]))
            if key in checked:
                continue
            if entry["storage"] == "gzip":
                source = safe_path(repo, entry["object"])
                with gzip.open(source, "rb") as stream:
                    actual = digest(stream)
            else:
                with safe_path(repo, entry["path"]).open("rb") as stream:
                    actual = digest(stream)
            if actual != (entry["sha256"], entry["size"]):
                raise ValueError("Checksum mismatch: " + entry["path"])
            checked.add(key)
        print(f"Verified {len(entries)} file entries ({len(checked)} stored contents).")
    if args.output is not None:
        destination = args.output.resolve()
        targets = [(entry, safe_path(destination, entry["path"])) for entry in packed]
        # Refuse all overwrites before writing anything.
        for _, target in targets:
            if target.exists():
                raise FileExistsError("Refusing to overwrite: " + str(target))
        for entry, target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(dir=target.parent)
            try:
                with os.fdopen(descriptor, "wb") as output:
                    with gzip.open(safe_path(repo, entry["object"]), "rb") as source:
                        shutil.copyfileobj(source, output)
                with open(temporary, "rb") as stream:
                    if digest(stream) != (entry["sha256"], entry["size"]):
                        raise ValueError("Checksum mismatch: " + entry["path"])
                # Exclusive creation also guards against an overwrite after preflight.
                with target.open("xb") as output, open(temporary, "rb") as source:
                    shutil.copyfileobj(source, output)
                os.utime(target, ns=(entry["mtime_ns"], entry["mtime_ns"]))
            finally:
                Path(temporary).unlink(missing_ok=True)
        print(f"Restored {len(targets)} files into {destination}")


if __name__ == "__main__":
    main()
