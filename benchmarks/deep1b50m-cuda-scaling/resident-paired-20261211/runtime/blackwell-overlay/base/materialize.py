"""Reconstruct and verify a published Figure 4 native runtime."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

from publish import CHUNK_BYTES, FILES, IMAGE, SOURCE

HEX = re.compile(r"[0-9a-f]{64}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_index(root, arch, limit=CHUNK_BYTES):
    content = (root / "runtime-publication.json").read_bytes()
    if len(content) > 1024**2:
        raise ValueError("Implausible runtime metadata extent")
    doc = json.loads(content)
    if (doc["schema"], doc["image"], doc["source"], doc["arch"],
            doc["build_id"], doc["chunk_bytes"]) != (
            "fer-figure4-runtime-chunks-v1", IMAGE, SOURCE, arch, root.name, limit):
        raise ValueError("Runtime metadata disagrees with expected image and source")
    chunks = doc["chunks"]
    files = doc["receipts"]
    if (not 1 <= len(chunks) <= 255 or not 0 < doc["raw_bytes"] <= 12 * 1024**3
            or not HEX.fullmatch(doc["raw_sha256"])
            or not HEX.fullmatch(doc["compressed_sha256"])
            or tuple(record["path"] for record in files) != FILES
            or sum(record["bytes"] for record in chunks) != doc["compressed_bytes"]
            or not all(0 < rec["bytes"] <= max(limit, 1024**2)
                       and HEX.fullmatch(rec["sha256"]) for rec in chunks + files)
            or not all(rec["path"] == f"chunks/part-{idx:05d}" and
                       (rec["bytes"] == limit or idx == len(chunks) - 1)
                       for idx, rec in enumerate(chunks))):
        raise ValueError("Wrong file list or chunk geometry")
    return content, doc


def verified_bytes(root, record):
    data = (root / record["path"]).read_bytes()
    if len(data) != record["bytes"] or sha(data) != record["sha256"]:
        raise ValueError(f"Publication content changed: {record['path']}")
    return data


def assemble(root, destination, arch, check_terminal=True, limit=CHUNK_BYTES):
    content, doc = read_index(root, arch, limit)
    ack = None
    if check_terminal:
        ack = json.loads((root / "verified-publication.json").read_bytes())
        if (ack["schema"], ack["publication_sha256"], ack["raw_sha256"],
                ack["build_id"], ack["status"], (root / "exit-code").read_bytes()) != (
                "fer-figure4-runtime-completed-v1", sha(content), doc["raw_sha256"],
                root.name, "COMPLETED", b"0\n"):
            raise ValueError("Missing clean independently verified CPU build")
        readback = (root / "runtime-readback.json").read_bytes()
        if ack["readback_sha256"] != sha(readback):
            raise ValueError("The independently read-back runtime receipt changed")
    if destination.exists():
        raise ValueError("Runtime output already exists")
    with tempfile.TemporaryDirectory(prefix="runtime-restore-", dir=destination.parent) as work:
        temp = Path(work)
        output = temp / "candidate"
        output.mkdir()
        rawfile = output / "runtime.tar"
        comp = temp / "runtime.tar.gz"
        digest = hashlib.sha256()
        with comp.open("xb") as stream:
            for record in doc["chunks"]:
                data = verified_bytes(root, record)
                digest.update(data)
                stream.write(data)
        if digest.hexdigest() != doc["compressed_sha256"]:
            raise ValueError("Compressed runtime aggregate SHA-256 differs")
        digest = hashlib.sha256()
        count = 0
        with gzip.open(comp, "rb") as source, rawfile.open("xb") as target:
            for block in iter(lambda: source.read(4 * 1024**2), b""):
                count += len(block)
                if count > doc["raw_bytes"]:
                    raise ValueError("Runtime decompression exceeded its sealed extent")
                digest.update(block)
                target.write(block)
        if count != doc["raw_bytes"] or digest.hexdigest() != doc["raw_sha256"]:
            raise ValueError("Runtime aggregate SHA-256 or extent differs")
        for record in doc["receipts"]:
            (output / record["path"]).write_bytes(verified_bytes(root, record))
        lock = dict(line.split("\t", 1) for line in
                    (output / "source-lock.tsv").read_text().splitlines())
        if (lock != SOURCE or (output / "runtime.sha256").read_text().split() !=
                [doc["raw_sha256"], "runtime.tar"]):
            raise ValueError("Original build source lock or raw archive seal differs")
        if ack:
            (output / "exit-code").write_bytes(b"0\n")
            shutil.copyfile(root / "verified-publication.json",
                            output / "verified-publication.json")
        output.rename(destination)
    return content, doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runtime", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("arch", choices=("90", "120"))
    a = p.parse_args()
    _, doc = assemble(a.runtime, a.output, a.arch)
    print(f"Verified native runtime {doc['build_id']} {doc['raw_sha256']}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Cannot materialize verified Figure 4 runtime: {exc}")
