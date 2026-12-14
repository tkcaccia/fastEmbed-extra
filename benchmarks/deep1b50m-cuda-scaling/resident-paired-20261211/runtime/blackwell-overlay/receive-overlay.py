"""Independently validate and acknowledge a private Blackwell overlay publication."""
import argparse
import json
from pathlib import Path
import re
import time

from huggingface_hub import HfApi

from overlay import IMAGE, canonical_json, checksum, checked_prefix, identity
from overlay import index, metadata, verify_overlay

BUCKET = "tkcaccia/fastembedr-faissr-knn-runner-20261113"
PREFIX = "figure4-resident-paired-20261211"
TERMINAL = {"COMPLETED", "ERROR", "CANCELED", "DELETED"}


def authenticated_copy(api, content, target, local):
    api.batch_bucket_files(BUCKET, add=[(content, target)])
    api.download_bucket_files(BUCKET, [(target, local)], raise_on_missing_files=True)
    if local.read_bytes() != content:
        raise ValueError(f"Independent API receipt differs: {local.name}")


def receive(api, job, name, work):
    state = api.inspect_job(job_id=job, namespace="tkcaccia")
    if (state.docker_image != IMAGE or state.flavor != "cpu-xl" or
            not any(name in argument for argument in state.command) or
            api.whoami().get("name") != "tkcaccia"):
        raise ValueError("Pinned Blackwell CPU build job or account differs")
    remote = f"{PREFIX}/{name}"
    local = work / name
    local.mkdir(parents=True, exist_ok=False)

    def wait_for(name, deadline):
        while time.monotonic() < deadline:
            full_path = f"{remote}/{name}"
            records = list(api.get_bucket_paths_info(BUCKET, [full_path]))
            if records and 0 < records[0].size <= 1024**2:
                api.download_bucket_files(BUCKET, [(records[0], local / name)],
                                          raise_on_missing_files=True)
                return
            state = api.inspect_job(job_id=job, namespace="tkcaccia").status.stage
            if state in TERMINAL:
                raise ValueError(f"Job ended before {name} became durable: {state}")
            time.sleep(3)
        raise TimeoutError(f"Timed out reading {name} through the authenticated API")

    stop = time.monotonic() + 1300
    wait_for("probe.json", stop)
    probe_raw, probe = metadata(local / "probe.json", "fer-figure4-overlay-probe-v1")
    if any(probe.get(k) != v for k, v in identity(name).items()):
        raise ValueError("Mounted preflight is not for the approved job prefix")
    ack = canonical_json(dict(schema="fer-figure4-overlay-probe-readback-v1",
        overlay_id=name, probe_sha256=checksum(probe_raw), job_id=job))
    authenticated_copy(api, ack, f"{remote}/probe-readback.json", local / "probe-readback.json")
    print(f"Verified mounted publication preflight for {job} / {name}", flush=True)

    wait_for("overlay.json", stop)
    sealed, manifest = index(local)
    expected = manifest["parts"] + manifest["receipts"]
    by_path = {f"{remote}/{entry['path']}": entry for entry in expected}
    while time.monotonic() < stop:
        files = list(api.get_bucket_paths_info(BUCKET, list(by_path)))
        if len(files) == len(by_path) and all(item.size == by_path[item.path]["bytes"] for item in files):
            api.download_bucket_files(BUCKET,
                [(item, local / by_path[item.path]["path"]) for item in files],
                raise_on_missing_files=True)
            break
        state = api.inspect_job(job_id=job, namespace="tkcaccia").status.stage
        if state in TERMINAL:
            raise ValueError(f"Job ended before complete mounted package publication: {state}")
        time.sleep(3)
    else:
        raise TimeoutError("Timed out reading the mounted Blackwell package archive")
    checked, doc, _ = verify_overlay(local, require_terminal=False)
    if checked != sealed or doc != manifest:
        raise ValueError("Package publication changed during authenticated readback")
    binding = dict(overlay_id=name, manifest_sha256=checksum(sealed),
                   archive_sha256=doc["archive_sha256"], job_id=job)
    ack = canonical_json(dict(schema="fer-figure4-overlay-readback-v1", **binding))
    authenticated_copy(api, ack, f"{remote}/overlay-readback.json", local / "overlay-readback.json")
    print(f"Verified mounted native packages for {job} / {doc['archive_sha256']}", flush=True)
    while time.monotonic() < stop:
        stage = api.inspect_job(job_id=job, namespace="tkcaccia").status.stage
        if stage == "COMPLETED":
            break
        if stage in TERMINAL:
            raise ValueError(f"Verified package payload has an unsuccessful job: {stage}")
        time.sleep(3)
    else:
        raise TimeoutError("Package payload verified but job has not finished cleanly")
    done = canonical_json(dict(schema="fer-figure4-overlay-completed-v1", **binding,
                               status="COMPLETED", readback_sha256=checksum(ack)))
    authenticated_copy(api, done, f"{remote}/overlay-completed.json", local / "overlay-completed.json")
    verify_overlay(local)
    print(done.decode().strip(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("overlay", type=checked_prefix)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{24}", args.job):
        parser.error("Expected a specific 24-character build job ID")
    receive(HfApi(), args.job, args.overlay, args.work)
