#!/usr/bin/env python3
"""Supervise one source-locked resident CAGRA Slurm case."""

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import lifecycle

ABORT = None


def stop_signal(signum, _frame):
    global ABORT
    ABORT = signal.Signals(signum).name


def write_json(path, value):
    temp = path.with_suffix(".part")
    with temp.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temp.replace(path)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_inputs(manifest, root):
    image = Path(manifest["image"]).resolve(strict=True)
    stat = image.stat()
    observed = [stat.st_ino, stat.st_size, int(stat.st_mtime)]
    if observed != manifest["image_compute_verified_identity"]:
        raise RuntimeError("Image identity differs from its CPU verification")
    if stat.st_mode & 0o222:
        raise RuntimeError("The candidate image must be read-only")
    for name, expected in manifest["case_file_sha256"].items():
        if file_digest(root / name) != expected:
            raise RuntimeError(f"Case file changed: {name}")
    if file_digest(root / "resident-pilot.R") != manifest["pilot_sha256"]:
        raise RuntimeError("Pilot source identity changed")
    return image


def assigned_devices(runtime, image, count, root, case, expected_model):
    if ABORT:
        raise RuntimeError(f"GPU allocation probe cancelled: {ABORT}")
    allocated = os.environ.get("SLURM_JOB_GPUS", "").split(",")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if any(not item for item in allocated + visible) or any(
            len(items) != count or len(set(items)) != count
            for items in (allocated, visible)):
        raise RuntimeError("Slurm GPU assignment and requested count differ")
    allocation = gpu_rows(allocated, "--query-gpu=uuid,name")
    if (len(allocation) != count or
            any(len(row) != 2 or not row[0].startswith("GPU-") or
                row[1] != expected_model for row in allocation)):
        raise RuntimeError("Slurm GPU UUIDs or model differ from the requested allocation")
    uuids = [row[0] for row in allocation]
    if len(set(uuids)) != count:
        raise RuntimeError("Slurm allocated duplicate GPU UUIDs")
    write_json(case / "admission.json", dict(
        slurm_job=os.environ["SLURM_JOB_ID"], scheduler_devices=allocated,
        visible_devices=visible, gpu_uuids=uuids, model=expected_model))
    probe = case / "device-probe"
    probe.mkdir()
    supervised_call([
        runtime, "exec", "--nv", "--cleanenv", "--bind", f"{root}:{root}:ro",
        "--env", f"CUDA_VISIBLE_DEVICES={','.join(visible)}", str(image),
        str(root / "visible-gpus")], uuids, probe, time_limit=20)
    with (probe / "worker.log").open() as output:
        inventory = list(csv.DictReader(output))
    if len(inventory) != count or [
            int(row["ordinal"]) for row in inventory] != list(range(count)):
        raise RuntimeError("Unexpected CUDA-visible device inventory")
    observed = [row["uuid"] for row in inventory]
    if set(observed) != set(uuids) or any(row["name"] != expected_model for row in inventory):
        raise RuntimeError("CUDA-visible UUIDs do not match the Slurm allocation")
    return visible, observed, inventory


def gpu_rows(uuids, query):
    output = lifecycle.checked_command([
        "nvidia-smi", "--id=" + ",".join(uuids), query,
        "--format=csv,noheader,nounits"], seconds=5)
    return [[item.strip() for item in line] for line in csv.reader(output.splitlines())]


def contexts(uuids):
    active = []
    for row in gpu_rows(uuids, "--query-compute-apps=pid,gpu_uuid"):
        if len(row) != 2 or not row[0].isdigit() or row[1] not in uuids:
            raise RuntimeError("Ambiguous assigned-GPU context telemetry")
        active.append(dict(pid=int(row[0]), uuid=row[1]))
    return active


def memory(uuids):
    sample = {}
    for row in gpu_rows(uuids, "--query-gpu=uuid,memory.used"):
        if len(row) != 2 or row[0] not in uuids or not row[1].isdigit():
            raise RuntimeError("Ambiguous assigned-GPU memory telemetry")
        sample[row[0]] = int(row[1])
    if set(sample) != set(uuids):
        raise RuntimeError("Memory telemetry omitted an assigned GPU")
    return sample


def cgroup_members():
    own = Path("/proc/self/cgroup").read_text()
    job = os.environ["SLURM_JOB_ID"]
    if f"job_{job}" not in own and f"job-{job}" not in own:
        raise RuntimeError("Cannot identify the current Slurm job cgroup")
    result = set()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if (proc / "cgroup").read_text() == own:
                result.add(int(proc.name))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return result


def observe_cleanup(pgid, uuids, baseline):
    for attempt in range(12):
        groups = lifecycle.group_pids(pgid)
        members = cgroup_members() - baseline
        active = contexts(uuids)
        if not (groups or members or active):
            return dict(verified=True, attempts=attempt + 1,
                        group=[], cgroup=[], contexts=[])
        time.sleep(1)
    return dict(verified=False, attempts=12, group=sorted(groups),
                cgroup=sorted(members), contexts=active)


def supervised_call(command, uuids, case, time_limit):
    if ABORT or contexts(uuids):
        raise RuntimeError("Assigned GPUs are occupied or the job is stopping")
    baseline = cgroup_members()
    peak = memory(uuids)
    deadline = time.monotonic() + time_limit
    failure = None
    exit_code = None
    with (case / "worker.log").open("x") as log:
        worker = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        lifecycle.log("worker_started", pid=worker.pid, pgid=worker.pid)
        try:
            while worker.poll() is None:
                if ABORT or time.monotonic() >= deadline:
                    raise RuntimeError(ABORT or "Application deadline expired")
                active = contexts(uuids)
                if {row["pid"] for row in active} - cgroup_members():
                    raise RuntimeError("Assigned GPU context is outside the job cgroup")
                peak = {u: max(peak[u], v) for u, v in memory(uuids).items()}
                time.sleep(1)
            exit_code = worker.returncode
            if exit_code != 0 or ABORT:
                failure = ABORT or f"Worker exit {exit_code}"
        except (RuntimeError, subprocess.SubprocessError, OSError, ValueError) as error:
            failure = str(error)
        finally:
            try:
                lifecycle.stop_group(worker.pid)
                exit_code = worker.wait(timeout=2)
                cleanup = observe_cleanup(worker.pid, uuids, baseline)
            except (RuntimeError, subprocess.SubprocessError, OSError, ValueError) as error:
                cleanup = dict(verified=False, error=str(error))
            write_json(case / "cleanup.json", dict(cleanup,
                worker_exit_code=exit_code, failure=failure, gpu_uuids=uuids,
                sampled_peak_total_device_mib=peak))
    if failure or exit_code != 0 or not cleanup["verified"]:
        raise RuntimeError("Pilot could not be accepted; see cleanup.json")


def main():
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGUSR1, stop_signal)
    manifest_path, gpu_count = sys.argv[1:]
    count = int(gpu_count)
    if (count not in (1, 2) or os.environ.get("SLURM_CPUS_PER_TASK") != "2" or
            not os.environ.get("SLURM_JOB_ID", "").isdigit()):
        raise RuntimeError("The pilot requires a one-node Slurm allocation with two CPUs")
    root = Path(manifest_path).resolve(strict=True).parent
    manifest = json.loads(Path(manifest_path).read_text())
    image = verify_inputs(manifest, root)
    runtime = shutil.which("apptainer") or shutil.which("singularity")
    if runtime is None:
        raise RuntimeError("An Apptainer-compatible runtime is required")
    case = root / ("case-" + os.environ["SLURM_JOB_ID"])
    case.mkdir(mode=0o700)
    visible, uuids, inventory = assigned_devices(
        runtime, image, count, root, case, "NVIDIA L40S")
    write_json(case / "allocation.json", dict(devices=inventory, gpu_uuids=uuids,
        host=os.uname().nodename, job_id=os.environ["SLURM_JOB_ID"], cpus=2,
        image_sha256=manifest["image_sha256"], source=manifest["package_source_ids"]))
    command = [runtime, "exec", "--nv", "--cleanenv",
        "--bind", f"{root}:{root}:ro",
        "--bind", f"{case}:{case}:rw", "--env", "CUDA_VISIBLE_DEVICES=" + ",".join(visible),
        "--env", "SLURM_JOB_ID=" + os.environ["SLURM_JOB_ID"],
        str(image), "/bin/bash", str(root / "inside.sh"),
        str(root / "resident-pilot.R"), str(case / "result.json"), str(count)]
    supervised_call(command, uuids, case, 100)
    result = json.loads((case / "result.json").read_text())
    if not result["target_met"] or result["device_count"] != count:
        raise RuntimeError("CAGRA recall or requested-device audit failed")
    (case / "terminal.txt").write_text("COMPLETE\n")


if __name__ == "__main__":
    main()
