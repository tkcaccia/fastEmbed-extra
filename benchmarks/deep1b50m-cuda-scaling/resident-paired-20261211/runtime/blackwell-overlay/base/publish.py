"""Publish closed runtime chunks to the mounted bucket and wait for API readback."""
import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

CHUNK_BYTES = 16 * 1024**2
IMAGE = ("docker.io/rapidsai/base@sha256:"
         "dd61559021e5e843c421c787aefdeaca130c1e815d4a9b2267b61e3705e47707")
SOURCE = {
    "fastEmbedR": "f642d6c0058168ed99407828ad4cd9634967f27a",
    "faissR": "57f5dccfcbb174be611ac115f4c2c463d661df8a",
    "gpuinfo": "a1122acf1cdf59c2fb2e19283353f3231d85bde3",
}
FILES = (
    "source-lock.tsv", "input.json", "input-evaluation.f32", "runtime.sha256",
    "library.sha256", "conda-lock.txt", "compiler-lock.txt", "rapids-lock.txt",
    "SHA256SUMS", "sessionInfo.txt",
)


def canonical_json(record):
    return (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode()


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def publish(dest, payload):
    with dest.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        try:
            os.fsync(stream.fileno())
        except OSError as exc:
            if exc.errno not in {errno.EINVAL, errno.EOPNOTSUPP}:
                raise
    return dict(path=dest.name, bytes=len(payload), sha256=checksum(payload))


def stage(raw, compressed, receipts, dest, arch, block=CHUNK_BYTES):
    if (arch, re.sub(r"-[0-9a-f]+$", "", dest.name)) not in {
            ("120", "build-blackwell"), ("90", "build-h200")}:
        raise ValueError("Unsupported Figure 4 architecture or output identity")
    sources = dict(line.split("\t", 1) for line in
                   (receipts / "source-lock.tsv").read_text().splitlines())
    if sources != SOURCE:
        raise ValueError("Source lock changed before runtime publication")
    raw_sha, name = (receipts / "runtime.sha256").read_text().split()
    if name != "runtime.tar" or not re.fullmatch(r"[0-9a-f]{64}", raw_sha):
        raise ValueError("Missing expected source archive identity")
    dest.mkdir(parents=False, exist_ok=False)
    chunks = dest / "chunks"
    chunks.mkdir()
    packaged = []
    compressed_sha = hashlib.sha256()
    with compressed.open("rb") as stream:
        for idx, payload in enumerate(iter(lambda: stream.read(block), b"")):
            rec = publish(chunks / f"part-{idx:05d}", payload)
            packaged.append(dict(rec, path=f"chunks/{rec['path']}"))
            compressed_sha.update(payload)
    if not packaged or sum(x["bytes"] for x in packaged) != compressed.stat().st_size:
        raise ValueError("Incomplete compressed payload")
    records = [publish(dest / name, (receipts / name).read_bytes()) for name in FILES]
    result = dict(schema="fer-figure4-runtime-chunks-v1", build_id=dest.name,
                  arch=arch, image=IMAGE, source=SOURCE, chunk_bytes=block,
                  raw_sha256=raw_sha, raw_bytes=raw.stat().st_size,
                  compressed_sha256=compressed_sha.hexdigest(),
                  compressed_bytes=compressed.stat().st_size,
                  chunks=packaged, receipts=records)
    return publish(dest / "runtime-publication.json", canonical_json(result)), result


def await_ack(dest, initial, result, seconds=360):
    path = dest / "runtime-readback.json"
    print(f"HF50M_RUNTIME_CHUNKS_CLOSED\t{dest.name}\t"
          f"{len(result['chunks'])}\t{initial['sha256']}", flush=True)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            value = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(3)
            continue
        if (value["schema"], value["build_id"], value["publication_sha256"],
                value["raw_sha256"], value["raw_bytes"], value["chunk_count"]) != (
                "fer-figure4-runtime-readback-v1", dest.name, initial["sha256"],
                result["raw_sha256"], result["raw_bytes"], len(result["chunks"])):
            raise ValueError("Independent runtime verification disagrees")
        if not re.fullmatch(r"[0-9a-f]{24}", value["job_id"]):
            raise ValueError("Invalid recovering CPU job identity")
        print(f"HF50M_RUNTIME_READBACK_VERIFIED\t{value['job_id']}\t"
              f"{result['raw_sha256']}", flush=True)
        return
    raise TimeoutError("The controller did not independently verify runtime publication")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "compressed", "receipts", "destination"):
        p.add_argument(name, type=Path)
    p.add_argument("arch", choices=("90", "120"))
    a = p.parse_args()
    initial, result = stage(a.raw, a.compressed, a.receipts, a.destination, a.arch)
    await_ack(a.destination, initial, result)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Durable Figure 4 runtime publication could not complete: {exc}")
