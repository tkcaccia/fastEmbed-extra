"""Publish and verify the three Blackwell package trees against a sealed H200 base."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import time

from base.publish import IMAGE, SOURCE, canonical_json, checksum, publish

BASE_ID = "build-h200-ce5d08c24ba4"
BASE_RAW = "094500315b1fdc6aa8a39ff238990b255957873ad7bc87f0051fea83851e35d8"
BASE_PUBLICATION = "9b661b008d444ca823135a7697cb2b3565f29a2b9759d0b023a34c4c7c20ea03"
BASE_TERMINAL = "6b1bb6377e960a4a6337ea36"
BASE_PATH = f"/results/deep1b50m-cuda-scaling/{BASE_ID}"
ARCH = "120"
PACKAGES = frozenset(SOURCE)
CHUNK_BYTES = 4 * 1024**2
ARCHIVE_LIMIT = 64 * 1024**2
UNPACK_LIMIT = 160 * 1024**2
LIBRARIES = {f"{name}/libs/{name}.so": f"lib/R/library/{name}/libs/{name}.so"
             for name in PACKAGES}
SEALS = ("source-lock.tsv", "library.sha256", "compiler-lock.txt", "conda-lock.txt",
         "rapids-lock.txt", "toolchain.txt", "sessionInfo.txt")


def metadata(path, schema):
    content = path.read_bytes()
    if len(content) > 1024**2:
        raise ValueError(f"Oversize control file: {path.name}")
    doc = json.loads(content)
    if doc["schema"] != schema:
        raise ValueError(f"Incompatible control schema: {path.name}")
    return content, doc


def checked_prefix(name):
    if not re.fullmatch(r"blackwell-overlay-[0-9a-f]{12}", name):
        raise ValueError("Expected fresh, scoped Blackwell destination")
    return name


def identity(prefix):
    return dict(overlay_id=checked_prefix(prefix), arch=ARCH, image=IMAGE, source=SOURCE,
                base_runtime=BASE_ID, base_raw_sha256=BASE_RAW, base_job=BASE_TERMINAL,
                base_publication_sha256=BASE_PUBLICATION)


def wait_for_ack(path, required, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            content, ack = metadata(path, required["schema"])
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(2)
            continue
        if any(ack.get(key) != value for key, value in required.items()):
            raise ValueError(f"Independent acknowledgement differs: {path.name}")
        if not re.fullmatch(r"[0-9a-f]{24}", ack["job_id"]):
            raise ValueError("Expected a scoped build job in the acknowledgement")
        return checksum(content)
    raise TimeoutError(f"Independent API acknowledgement missing: {path.name}")


def preflight(dest):
    dest.mkdir(exist_ok=False)
    doc = dict(schema="fer-figure4-overlay-probe-v1", **identity(dest.name))
    receipt = publish(dest / "probe.json", canonical_json(doc))
    ack = dict(schema="fer-figure4-overlay-probe-readback-v1", overlay_id=dest.name,
               probe_sha256=receipt["sha256"])
    print(f"HF50M_OVERLAY_PROBE_CLOSED\t{dest.name}\t{receipt['sha256']}", flush=True)
    wait_for_ack(dest / "probe-readback.json", ack, 90)
    print(f"HF50M_OVERLAY_PROBE_VERIFIED\t{dest.name}", flush=True)


def check_base(root):
    body, index = metadata(root / "runtime-publication.json", "fer-figure4-runtime-chunks-v1")
    _, complete = metadata(root / "verified-publication.json", "fer-figure4-runtime-completed-v1")
    if (root.name != BASE_ID or checksum(body) != BASE_PUBLICATION or
            index["raw_sha256"] != BASE_RAW or complete["job_id"] != BASE_TERMINAL or
            complete["status"] != "COMPLETED"):
        raise ValueError("The exact independently verified H200 dependency runtime is required")


def library_digests(raw):
    expected = {}
    paths = {install: member for member, install in LIBRARIES.items()}
    for line in raw.decode().splitlines():
        digest, path = line.split()
        if path not in paths or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Library receipt contains an unexpected package or digest")
        member = paths[path]
        if member in expected:
            raise ValueError("Duplicate library in receipt")
        expected[member] = digest
    if expected.keys() != LIBRARIES.keys():
        raise ValueError("Missing installed native library in receipt")
    return expected


def build_archive(library, path):
    with tarfile.open(path, "x:gz", compresslevel=3) as archive:
        for package in sorted(PACKAGES):
            archive.add(library / package, arcname=package)


def verify_archive(source, native, destination=None):
    expected = library_digests(native)
    seen = {}
    total = 0
    manifests = {f"{package}/DESCRIPTION" for package in PACKAGES}
    with tarfile.open(fileobj=source, mode="r:gz") as archive:
        for member in archive:
            dest = PurePosixPath(member.name)
            if (not dest.parts or dest.parts[0] not in PACKAGES or
                    dest.is_absolute() or ".." in dest.parts or member.name != str(dest) or
                    member.name in seen or len(seen) >= 10000 or
                    not (member.isfile() or member.isdir())):
                raise ValueError(f"Unsafe or unexpected archive entry: {member.name}")
            seen[member.name] = None
            total += member.size
            if total > UNPACK_LIMIT:
                raise ValueError("Package archive exceeds bounded expanded size")
            if member.isdir():
                if destination is not None:
                    (destination / dest).mkdir(parents=True, exist_ok=True)
                continue
            with archive.extractfile(member) as stream:
                data = stream.read()
            if len(data) != member.size:
                raise ValueError("Truncated installed package entry")
            seen[member.name] = checksum(data)
            if destination is not None:
                output = destination / dest
                output.parent.mkdir(parents=True, exist_ok=True)
                with output.open("xb") as stream:
                    stream.write(data)
                output.chmod(member.mode & 0o755)
    if not manifests <= seen.keys() or any(seen.get(path) != dig for path, dig in expected.items()):
        raise ValueError("Installed descriptions or native libraries do not match")


def publish_overlay(library, records, dest):
    checked_prefix(dest.name)
    if dict(line.split("\t", 1) for line in
                 (records / "source-lock.tsv").read_text().splitlines()) != SOURCE:
        raise ValueError("Original fastEmbedR package source lock changed")
    path = records / "packages.tar.gz"
    build_archive(library, path)
    with path.open("rb") as stream:
        verify_archive(stream, (records / "library.sha256").read_bytes())
    size = path.stat().st_size
    if not 0 < size <= ARCHIVE_LIMIT:
        raise ValueError("Invalid compressed package extent")
    parts = []
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for i, chunk in enumerate(iter(lambda: stream.read(CHUNK_BYTES), b"")):
            parts.append(publish(dest / f"part-{i:04d}", chunk))
            digest.update(chunk)
    files = [publish(dest / name, (records / name).read_bytes()) for name in SEALS]
    result = dict(schema="fer-figure4-overlay-v1", **identity(dest.name), parts=parts,
                  receipts=files, compressed_bytes=size, archive_sha256=digest.hexdigest())
    receipt = publish(dest / "overlay.json", canonical_json(result))
    ack = dict(schema="fer-figure4-overlay-readback-v1", overlay_id=dest.name,
               manifest_sha256=receipt["sha256"], archive_sha256=result["archive_sha256"])
    print(f"HF50M_OVERLAY_CLOSED\t{dest.name}\t{size}\t{len(parts)}\t{receipt['sha256']}",
          flush=True)
    wait_for_ack(dest / "overlay-readback.json", ack, 180)
    print(f"HF50M_OVERLAY_COMPLETE_DURABLE\t{dest.name}\t{result['archive_sha256']}", flush=True)


def index(root):
    content, doc = metadata(root / "overlay.json", "fer-figure4-overlay-v1")
    id_fields = identity(root.name)
    if any(doc.get(key) != value for key, value in id_fields.items()):
        raise ValueError("Blackwell overlay does not bind the approved source and H200 base")
    parts, seals = doc["parts"], doc["receipts"]
    if (not 1 <= len(parts) <= ARCHIVE_LIMIT // CHUNK_BYTES or
            tuple(rec["path"] for rec in seals) != SEALS or
            not all(0 < rec["bytes"] <= CHUNK_BYTES and
                    re.fullmatch(r"[0-9a-f]{64}", rec["sha256"]) for rec in parts + seals) or
            not all(rec["path"] == f"part-{i:04d}" and
                    (rec["bytes"] == CHUNK_BYTES or i == len(parts) - 1)
                    for i, rec in enumerate(parts)) or
            sum(rec["bytes"] for rec in parts) != doc["compressed_bytes"] or
            not re.fullmatch(r"[0-9a-f]{64}", doc["archive_sha256"])):
        raise ValueError("Package publication chunk or receipt layout differs")
    return content, doc


def checked_file(root, rec):
    data = (root / rec["path"]).read_bytes()
    if len(data) != rec["bytes"] or checksum(data) != rec["sha256"]:
        raise ValueError(f"Durable package content differs: {rec['path']}")
    return data


def verify_overlay(root, destination=None, require_terminal=True):
    content, doc = index(root)
    if require_terminal:
        proof, ack = metadata(root / "overlay-readback.json", "fer-figure4-overlay-readback-v1")
        _, done = metadata(root / "overlay-completed.json", "fer-figure4-overlay-completed-v1")
        seal = dict(overlay_id=root.name, manifest_sha256=checksum(content),
                    archive_sha256=doc["archive_sha256"])
        if (any(ack.get(k) != v or done.get(k) != v for k, v in seal.items()) or
                done["status"] != "COMPLETED" or done["readback_sha256"] != checksum(proof) or
                done["job_id"] != ack["job_id"] or not re.fullmatch(r"[0-9a-f]{24}", done["job_id"])):
            raise ValueError("A clean independently verified Blackwell build is required")
    archive = b"".join(checked_file(root, rec) for rec in doc["parts"])
    receipts = {rec["path"]: checked_file(root, rec) for rec in doc["receipts"]}
    if checksum(archive) != doc["archive_sha256"]:
        raise ValueError("Aggregate Blackwell package archive digest differs")
    if dict(line.split("\t", 1) for line in receipts["source-lock.tsv"].decode().splitlines()) != SOURCE:
        raise ValueError("Package source receipts disagree")
    verify_archive(io.BytesIO(archive), receipts["library.sha256"], destination)
    return content, doc, receipts


def install_overlay(root, runtime, scratch):
    if not runtime.is_dir() or scratch.exists():
        raise ValueError("Require a fresh overlay staging path and a verified extracted base")
    before = dict(line.split("\t", 1) for line in (runtime / "source-lock.tsv").read_text().splitlines())
    if before != SOURCE:
        raise ValueError("Installed dependency source identity differs")
    scratch.mkdir()
    _, _, records = verify_overlay(root, scratch)
    library = runtime / "lib/R/library"
    backup = scratch / "previous"
    backup.mkdir()
    for name in sorted(PACKAGES):
        (library / name).rename(backup / name)
        (scratch / name).rename(library / name)
    (runtime / "library.sha256").write_bytes(records["library.sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    for name, count in (("preflight", 1), ("check-base", 1), ("publish", 3), ("install", 3)):
        cmd = commands.add_parser(name)
        cmd.add_argument("paths", nargs=count, type=Path)
    args = parser.parse_args()
    handlers = {"preflight": preflight, "check-base": check_base,
                "publish": publish_overlay, "install": install_overlay}
    handlers[args.command](*args.paths)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Cannot verify Blackwell runtime overlay: {exc}")
