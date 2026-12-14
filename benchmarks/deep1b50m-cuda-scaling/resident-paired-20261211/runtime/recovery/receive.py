"""Check uploaded mounted chunks independently while the CPU build stays open."""
import argparse
import json
from pathlib import Path
import re
import sys
import time

from huggingface_hub import HfApi
from materialize import assemble, read_index
from publish import IMAGE, canonical_json, checksum

BUCKET = "tkcaccia/fastembedr-faissr-knn-results-20261113"
ROOT = "deep1b50m-cuda-scaling"


def live_files(api, prefix):
    return {item.path.removeprefix(prefix + "/"): item
            for item in api.list_bucket_tree(BUCKET, prefix=prefix, recursive=True)
            if hasattr(item, "size")}


def receive(api, job, prefix, arch, work, timeout=1600):
    state = api.inspect_job(job_id=job, namespace="tkcaccia")
    if state.docker_image != IMAGE or state.flavor != "cpu-xl":
        raise ValueError("The exact pinned CUDA image/CPU build did not submit")
    if not state.command or not any(prefix.split("/")[-1] in item for item in state.command):
        raise ValueError("Expected publication identity is absent from the CPU build command")
    if api.whoami().get("name") != "tkcaccia":
        raise ValueError("Unexpected private bucket identity")
    staged = work / prefix.split("/")[-1]
    staged.mkdir(parents=True, exist_ok=False)
    end = time.monotonic() + timeout
    name = "runtime-publication.json"
    while time.monotonic() < end:
        files = live_files(api, prefix)
        if name in files and 0 < files[name].size <= 1024**2:
            api.download_bucket_files(BUCKET, [(files[name], staged / name)],
                                      raise_on_missing_files=True)
            content, index = read_index(staged, arch)
            expected = index["chunks"] + index["receipts"]
            if all(rec["path"] in files and files[rec["path"]].size == rec["bytes"]
                   for rec in expected):
                break
        state = api.inspect_job(job_id=job, namespace="tkcaccia")
        if state.status.stage in {"COMPLETED", "ERROR", "CANCELED", "DELETED"}:
            raise ValueError(f"Build ended before complete mounted publication: {state.status.stage}")
        time.sleep(4)
    else:
        raise TimeoutError("Timed out waiting for all mounted runtime chunks")
    (staged / "chunks").mkdir()
    api.download_bucket_files(BUCKET, [(files[rec["path"]], staged / rec["path"])
                            for rec in expected], raise_on_missing_files=True)
    readback, exact = assemble(staged, work / "independent-runtime", arch,
                               check_terminal=False)
    if readback != content or exact != index:
        raise ValueError("Independent metadata or payload changed")
    acknowledgement = dict(schema="fer-figure4-runtime-readback-v1",
        build_id=staged.name, job_id=job, publication_sha256=checksum(content),
        raw_sha256=index["raw_sha256"], raw_bytes=index["raw_bytes"],
        chunk_count=len(index["chunks"]))
    proof = canonical_json(acknowledgement)
    ack_target = f"{prefix}/runtime-readback.json"
    api.batch_bucket_files(BUCKET, add=[(proof, ack_target)])
    ack_file = staged / "runtime-readback.json"
    api.download_bucket_files(BUCKET, [(ack_target, ack_file)], raise_on_missing_files=True)
    if ack_file.read_bytes() != proof:
        raise ValueError("Independent runtime acknowledgement differs")
    print(f"Verified and acknowledged native runtime {staged.name} {index['raw_sha256']}",
          flush=True)
    until = time.monotonic() + 480
    while time.monotonic() < until:
        state = api.inspect_job(job_id=job, namespace="tkcaccia")
        if state.status.stage == "COMPLETED":
            break
        if state.status.stage in {"ERROR", "CANCELED", "DELETED"}:
            raise ValueError(f"CPU runtime build did not finish cleanly: {state.status.stage}")
        time.sleep(4)
    else:
        raise TimeoutError("Runtime is verified but the build has not become terminal")
    marker = canonical_json(dict(schema="fer-figure4-runtime-completed-v1",
        build_id=staged.name, status="COMPLETED", job_id=job,
        publication_sha256=checksum(content), raw_sha256=index["raw_sha256"],
        readback_sha256=checksum(proof)))
    api.batch_bucket_files(BUCKET, add=[(marker, f"{prefix}/verified-publication.json"),
                                       (b"0\n", f"{prefix}/exit-code")])
    for name, expected in (("verified-publication.json", marker), ("exit-code", b"0\n")):
        api.download_bucket_files(BUCKET, [(f"{prefix}/{name}", staged / name)],
                                  raise_on_missing_files=True)
        if (staged / name).read_bytes() != expected:
            raise ValueError(f"Public durable control did not verify: {name}")
    print(marker.decode().strip(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job")
    p.add_argument("build_id")
    p.add_argument("arch", choices=("90", "120"))
    p.add_argument("work", type=Path)
    a = p.parse_args()
    architecture = "blackwell" if a.arch == "120" else "h200"
    if not re.fullmatch(r"[0-9a-f]{24}", a.job) or not re.fullmatch(
            rf"build-{architecture}-[0-9a-f]{{12}}", a.build_id) or not a.work.is_dir():
        p.error("Require exact CPU cloud job, scoped prefix, and local readback path")
    receive(HfApi(), a.job, f"{ROOT}/{a.build_id}", a.arch, a.work)


if __name__ == "__main__":
    main()
