#!/usr/bin/env python3
"""Run one foreground worker and publish its evidence without a shell EXIT trap.

Use a fresh working directory containing the worker scripts. Example:
    python3 publish_worker.py /results/FRESH-ID \
        --require metrics/complete.json --require metrics/warm-complete.json \
        -- bash -euo pipefail worker.sh

The wrapper creates records/ in the current directory. The supplied command
writes there and must wait for its own children. No job or network API is used.
A valid checksum certifies transfer integrity, not scientific success.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ARCHIVE = "observations.tar.gz"
MAX_COMPRESSED = 32 * 1024**2
MAX_RAW = 256 * 1024**2


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def publish(records, output):
    size = 0
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / ARCHIVE
        with tarfile.open(archive, "w:gz", dereference=True) as tar:
            for path in [records, *sorted(records.rglob("*"))]:
                if path.is_symlink() or not (path.is_file() or path.is_dir()):
                    raise ValueError("Only ordinary records can be published")
                if path.is_file():
                    size += path.stat().st_size
                    if size > MAX_RAW:
                        raise ValueError("Uncompressed records exceed the limit")
                tar.add(path, arcname=str(path.relative_to(records.parent)),
                        recursive=False)
        if archive.stat().st_size >= MAX_COMPRESSED:
            raise ValueError("Compressed archive exceeds the limit")
        expected = digest(archive)
        remote = output / ARCHIVE
        with archive.open("rb") as src, remote.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if digest(remote) != expected:
            raise ValueError("Published archive failed readback")
        line = f"{expected}  {ARCHIVE}\n"
        receipt = output / "sha256"
        with receipt.open("xb") as dst:
            dst.write(line.encode("ascii"))
        if receipt.read_bytes() != line.encode("ascii"):
            raise ValueError("Published checksum failed readback")
        print(line, end="", flush=True)


def run(output, required, command):
    records = Path("records")
    for name in required:
        if name.is_absolute() or ".." in name.parts:
            raise ValueError("Required outputs must be relative to records/")
    if output.resolve().is_relative_to(records.resolve()):
        raise ValueError("Output must be outside records/")
    output.mkdir()
    records.mkdir()
    try:
        rc = subprocess.run(command, check=False).returncode
    except OSError as exc:
        print(f"Worker launch failed: {exc}", file=sys.stderr)
        rc = 127
    print(f"Worker exit {rc}", flush=True)
    missing = [str(name) for name in required
               if not (records / name).is_file() or not (records / name).stat().st_size]
    status = rc if rc >= 0 else 128 - rc
    if missing:
        print(f"Missing or empty evidence: {missing}", file=sys.stderr)
        status = status or 65
    with (records / "publication-status.json").open("x") as dst:
        json.dump(dict(worker_returncode=rc, missing=missing,
                       effective_exit=status), dst, sort_keys=True)
        dst.write("\n")
    publish(records, output)
    return status


def main(argv):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--require", action="append", type=Path, default=[])
    if "--" not in argv or argv.index("--") == len(argv) - 1:
        parser.error("Supply -- followed by a worker command")
    split = argv.index("--")
    args = parser.parse_args(argv[:split])
    try:
        return run(args.output, args.require, argv[split + 1:])
    except (OSError, ValueError, tarfile.TarError) as exc:
        print(f"Publication failed: {exc}", file=sys.stderr)
        return 74


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
