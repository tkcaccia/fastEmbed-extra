"""Run the audited matched embedding plan one size and stage at a time."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import time

import plan

HERE = Path(__file__).resolve().parent
CUDA_LEASE = Path("/mnt/sata_ssd/benchmarks/fastEmbedR/deep1b1b-cuda-20261204/cuda-campaign.lock")


def cpu_rows(pid):
    raw = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss="],
                                  text=True, timeout=4)
    family = {pid}
    rss = {}
    for line in raw.splitlines():
        row, parent, memory = map(int, line.split())
        rss[row] = (parent, memory * 1024)
    before = -1
    while len(family) != before:
        before = len(family)
        family.update(row for row, (parent, _) in rss.items() if parent in family)
    return sum(rss[row][1] for row in family if row in rss)


def disk_bytes(path):
    total = 0
    for root, directories, names in os.walk(path):
        for name in names:
            try:
                total += (Path(root) / name).lstat().st_blocks * 512
            except FileNotFoundError:
                pass
    return total


def nvidia(query, value):
    return subprocess.check_output(["nvidia-smi", f"--query-{query}={value}",
                                    "--format=csv,noheader,nounits"],
                                   text=True, timeout=6).strip()


def metal_idle():
    result = subprocess.check_output(["ioreg", "-r", "-c", "IOAccelerator", "-l"],
                                     text=True, timeout=8)
    found = re.findall(r'"Device Utilization %"\s*=\s*([0-9]+)', result)
    return bool(found) and max(map(int, found)) <= 5


def available():
    if platform.system() != "Linux":
        raw = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        return int(raw)
    data = dict(line.split(": ", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(data["MemAvailable"].split()[0]) * 1024


def ownership_guard(backend):
    if backend == "cuda":
        return not nvidia("compute-apps", "pid")
    if backend == "metal":
        return metal_idle()
    return True


def with_gpus_missing(state, backend):
    result = dict(state["env"])
    if state["site"] == "linux" and backend == "cpu":
        result["CUDA_VISIBLE_DEVICES"] = "-1"
    return result


def process_receipt(process, _):
    raise SystemExit(128 + process)


def close_group(child):
    for item, grace in ((signal.SIGTERM, 8), (signal.SIGKILL, 8)):
        try:
            os.killpg(child.pid, item)
        except ProcessLookupError:
            return True
        try:
            child.wait(timeout=grace)
            os.killpg(child.pid, 0)
        except ProcessLookupError:
            return True
        except subprocess.TimeoutExpired:
            pass
    return False


def step(state, case, parameters, timeout, live_caps=None):
    """Bound only an owned worker; retain failed fits and resource evidence."""
    phase = parameters["phase"]
    output = case / f"{phase}-plan.json"
    plan.write_json(output, parameters)
    log = case / f"{phase}.log"
    marker = case / "timed.active"
    peaks = {"process_rss_bytes": 0, "timed_process_rss_bytes": 0,
             "peak_ssd_bytes": 0, "timed_ssd_bytes": 0, "timed_cuda_vram_bytes": None}
    backend = parameters.get("backend", "cpu")
    gpu = phase in ("fit", "knn") and backend != "cpu"
    reason = None
    if gpu and not ownership_guard(backend):
        result = {"status": "device_busy", "cleanup_verified": True, "worker_started": False}
        plan.write_json(case / f"{phase}-terminal.json", result)
        print(json.dumps({"case": case.name, "phase": phase, **result}), flush=True)
        return result
    start = time.monotonic()
    command = [state["rscript"], "--vanilla", str(HERE / "worker.R"), str(output), str(HERE)]
    if state["site"] == "mac":
        command[:0] = ["/usr/bin/time", "-l"]
    with log.open("xb") as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                 env=with_gpus_missing(state, backend), start_new_session=True)
        try:
            while child.poll() is None:
                rss = cpu_rows(child.pid)
                scratch = disk_bytes(case)
                peaks["process_rss_bytes"] = max(peaks["process_rss_bytes"], rss)
                peaks["peak_ssd_bytes"] = max(peaks["peak_ssd_bytes"], scratch)
                elapsed = time.monotonic() - start
                timed = phase == "knn" or marker.is_file()
                if timed:
                    peaks["timed_process_rss_bytes"] = max(peaks["timed_process_rss_bytes"], rss)
                    peaks["timed_ssd_bytes"] = max(peaks["timed_ssd_bytes"], scratch)
                if gpu and backend == "cuda":
                    listed = nvidia("compute-apps", "pid,used_gpu_memory")
                    seen = [line.split(",") for line in listed.splitlines()]
                    assigned = [int(mib) * 2**20 for proc, mib in seen if int(proc) == child.pid]
                    if any(int(proc) != child.pid for proc, _ in seen):
                        reason = "device_preempted"
                        break
                    if timed and assigned:
                        previous = peaks["timed_cuda_vram_bytes"] or 0
                        peaks["timed_cuda_vram_bytes"] = max(previous, *assigned)
                if live_caps and live_caps.get("ram") and rss > live_caps["ram"]:
                    reason = "ram_cap"
                if live_caps and live_caps.get("vram") and (
                        peaks["timed_cuda_vram_bytes"] or 0) > live_caps["vram"]:
                    reason = "vram_cap"
                if elapsed >= timeout:
                    reason = "timeout"
                if reason:
                    break
                time.sleep(0.2 if state["smoke"] else 1.0)
        except BaseException:
            close_group(child)
            raise
        cleaned = close_group(child)
    if gpu:
        if backend == "cuda":
            cleaned = cleaned and ownership_guard(backend)
        else:
            # Metal may remain briefly busy while outstanding command buffers retire.
            for _ in range(8):
                if metal_idle():
                    break
                time.sleep(1)
            cleaned = cleaned and metal_idle()
    if phase == "fit":
        # A subsecond smoke can complete between polls. It does not supply
        # a memory result for a production figure.
        peaks["timed_ssd_bytes"] = max(peaks["timed_ssd_bytes"], disk_bytes(case))
    if state["site"] == "mac" and phase in ("knn", "fit"):
        footprint = re.search(r"(?m)^\s*(\d+)\s+peak memory footprint$", log.read_text())
        footprint = int(footprint[1]) if footprint else None
        peaks["worker_mac_physical_footprint_bytes"] = footprint
        if (not reason and footprint and live_caps and live_caps.get("ram")
                and footprint > live_caps["ram"]):
            reason = "unified_memory_cap"
    result = {"status": reason or ("pass" if child.returncode == 0 else "worker_failed"),
              "cleanup_verified": cleaned, "worker_started": True,
              "elapsed_worker_s": time.monotonic() - start, "exit": child.returncode,
              "resources": peaks}
    plan.write_json(case / f"{phase}-terminal.json", result)
    print(json.dumps({"case": case.name, "phase": phase, **result}), flush=True)
    if not cleaned:
        raise RuntimeError(f"Cannot confirm worker cleanup in {case}")
    return result


def settings(control, dataset, state, case, scratch):
    source = control["reference"]
    plan.require(plan.stamp(Path(source["path"])) == source["stat"],
                 "Shared Deep1B file changed.")
    return {"library": state["library"], "reference": source, "rows": dataset["rows"],
            "input_payload_sha256": dataset["input_payload_sha256"],
            "controls": dataset["fit_controls"], "case": str(case),
            "scratch": str(scratch), "graph_prefix": str(state["graph"] / "knn"),
            "exact_knn_rows": dataset["exact_knn_rows"], "quality_rows": dataset["quality_rows"]}


def audit_graph(dir_path, rows):
    """Verify the entire public file-backed graph, with bounded memory."""
    import numpy as np

    raw = [dir_path / name for name in ("knn.indices.u32", "knn.distances.f32")]
    stamp = [plan.stamp(path) for path in raw]
    plan.require(all(info[2] == rows * 120 for info in stamp), "Wrong graph extents.")
    digests = [__import__("hashlib").sha256(), __import__("hashlib").sha256()]
    with raw[0].open("rb") as index, raw[1].open("rb") as values:
        for first in range(0, rows, 32768):
            size = min(32768, rows - first)
            items = [stream.read(size * 120) for stream in (index, values)]
            plan.require(all(len(item) == size * 120 for item in items), "Graph is truncated.")
            for digest, item in zip(digests, items):
                digest.update(item)
            ids = np.frombuffer(items[0], dtype="<u4").reshape(-1, 30)
            dist = np.frombuffer(items[1], dtype="<f4").reshape(-1, 30)
            ranked = np.sort(ids, axis=1)
            source = np.arange(first + 1, first + size + 1)[:, None]
            plan.require(bool(((ids >= 1) & (ids <= rows) & (ids != source)).all())
                         and bool((np.diff(ranked, axis=1) != 0).all())
                         and bool(np.isfinite(dist).all()) and bool((dist >= 0).all())
                         and bool((dist[:, 1:] >= dist[:, :-1]).all()),
                         "Graph has invalid IDs, distances or ranks.")
    for item, before in zip(raw, stamp):
        plan.require(plan.stamp(item) == before, "Graph changed during its bounded audit.")
        item.chmod(0o400)
    return {"rows": rows, "rank": 30, "verified": True,
            "parts": [{"path": str(path), "stat": plan.stamp(path), "sha256": sha.hexdigest()}
                      for path, sha in zip(raw, digests)]}


def graph_stage(control, dataset, state, run):
    case = run / "graph"
    case.mkdir(mode=0o700)
    state["graph"] = case
    timeout = 180 if state["smoke"] else 8 * 3600
    for phase in ("knn", "recall"):
        p = settings(control, dataset, state, case, run / "graph-scratch")
        p.update(dataset["graph_policy"], phase=phase)
        p["backend"] = p["builder_backend"] if phase == "knn" else "cpu"
        # The single device is selected in the process environment. Passing an
        # explicit index disables the native compact CAGRA planner.
        p["devices"] = None
        if step(state, case, p, timeout, p["memory_policy"])["status"] != "pass":
            return None
    recall = json.loads((case / "recall.json").read_text())
    sealed = audit_graph(case, dataset["rows"])
    sealed["recall"] = recall
    plan.write_json(case / "graph-audit.json", sealed)
    return sealed


def resident_admission(p):
    if p["route"] != "resident":
        return None
    minimum = p["rows"] * (240 + (384 if p["method"] == "tsne" else 0))
    measured = available()
    if minimum > measured:
        return {"status": "hardware_limited", "resource": "host_RAM",
                "minimum_input_bytes": minimum, "available_bytes": measured}
    return None


def cell_group(control, dataset, state, run, graph, cell):
    timeout = 180 if state["smoke"] else 8 * 3600
    previous_long = False
    for seed in control["seeds"]:
        case = run / f"{cell['id']}-s{seed}"
        case.mkdir(mode=0o700)
        scratch = case / "private-scratch"
        scratch.mkdir(mode=0o700)
        p = settings(control, dataset, state, case, scratch)
        p.update(cell, seed=seed, phase="fit", devices=0 if cell["backend"] == "cuda" else None)
        decision = resident_admission(p)
        if previous_long:
            decision = {"status": "skipped_one_hour_rule"}
        elif graph is None:
            decision = {"status": "dependency_blocked", "graph_mean_recall": None}
        elif cell["route"] == "file_backed":
            have = shutil.disk_usage(scratch).free
            # Final layout alone is a strict lower bound; the package checks
            # the selected graph builder's own scratch before allocating it.
            target = p["rows"] * 8
            if have < target:
                decision = {"status": "hardware_limited", "resource": "SSD",
                            "required_preflight_bytes": target, "available_bytes": have}
        if decision is None:
            plan.require(all(plan.stamp(Path(part["path"])) == part["stat"]
                             for part in graph["parts"]), "Shared graph was replaced.")
            result = step(state, case, p, timeout, p["memory_policy"])
            decision = result
            if result["status"] == "pass":
                measured = json.loads((case / "fit.json").read_text())
                path = Path(measured["layout"])
                p.update(phase="audit", backend="cpu", layout_to_audit=str(path))
                output = step(state, case, p, timeout=300 if state["smoke"] else 3600)
                if output["status"] == "pass":
                    target = case / "layout.f32"
                    if path != target:
                        path.rename(target)
                    decision = dict(status="pass", graph_parts_sha256=[x["sha256"] for x in graph["parts"]],
                                    graph_mean_recall=graph["recall"]["mean_recall"],
                                    graph_recall_target=graph["recall"]["target"],
                                    graph_recall_target_met=(graph["recall"]["mean_recall"] >= graph["recall"]["target"]),
                                    layout_sha256=plan.digest(target),
                                    layout_path=str(target),
                                    layout_bytes=target.stat().st_size,
                                    fit_sha256=plan.digest(case / "fit.json"),
                                    audit_sha256=plan.digest(case / "quality.json"))
                    previous_long = seed == control["seeds"][0] and measured["fit_seconds"] > 3600
                else:
                    decision = {**output, "status": "audit_failed"}
        plan.write_json(case / "terminal.json", decision)
        shutil.rmtree(scratch)


def run(args):
    control = json.loads(args.plan.read_text())
    site = "linux" if platform.system() == "Linux" else "mac"
    plan.require(control["site"] == site and control["package_main"] == plan.PACKAGE,
                 "Wrong workstation or live package lock.")
    plan.require(control["smoke"] or args.full, "Explicit full flag required for production cells.")
    source = args.source_lock.read_text().splitlines()
    names = dict(line.split("\t") for line in source)
    actual = dict(names)
    actual["fastEmbedR"] = plan.PACKAGE["fastEmbedR"] if (
        control["smoke"] and names["fastEmbedR"] == plan.EXECUTION_HEAD) else names["fastEmbedR"]
    plan.require(actual == plan.PACKAGE, "Installed source lock differs; rebuild before benchmarking.")
    root, library = args.output.absolute(), args.library.resolve(strict=True)
    if site == "mac":
        safe_mac = Path("/Users/silvanopiazza/Documents/Stefano")
        plan.require(root.parent.resolve(strict=True).is_relative_to(safe_mac),
                     "Mac writes are restricted to the Stefano tree.")
    root.mkdir(mode=0o700)
    built = {}
    for package in plan.PACKAGE:
        library_file = library / package / "libs" / f"{package}.so"
        built[package] = plan.digest(library_file)
    state = {"site": site, "library": str(library), "smoke": control["smoke"],
             "rscript": os.environ.get("RSCRIPT", "Rscript"),
             "env": dict(os.environ, R_LIBS=f"{library}:{os.environ.get('R_LIBS', '')}",
                         R_LIBS_USER=str(library), OMP_NUM_THREADS="8",
                         OPENBLAS_NUM_THREADS="1", R_PROFILE_USER="/dev/null",
                         R_ENVIRON_USER="/dev/null")}
    if site == "linux":
        uuids = nvidia("gpu", "uuid").splitlines()
        plan.require(len(uuids) == 1 and uuids[0].startswith("GPU-"),
                     "Chiamaka plan expects one physical CUDA device.")
        state["env"].update(CUDA_VISIBLE_DEVICES=uuids[0], CUDA_DEVICE_ORDER="PCI_BUS_ID")
    plan.write_json(root / "campaign-lock.json", {"plan_sha256": plan.digest(args.plan),
        "package_source": names, "native_library_sha256": built,
        "source_code_sha256": {name: plan.digest(HERE / name) for name in
                               ("run.py", "plan.py", "worker.R", "embedding-neighbors.R")},
        "system": platform.platform(), "python": sys.version, "library": str(library)})
    lease = CUDA_LEASE if site == "linux" else root / "metal-admission.lock"
    with lease.open("rb" if site == "linux" else "wb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for dataset in control["datasets"]:
            target = root / f"n{dataset['rows']}"
            target.mkdir(mode=0o700)
            graph = graph_stage(control, dataset, state, target)
            for cell in dataset["cells"]:
                cell_group(control, dataset, state, target, graph, cell)
            if graph:
                # Retain hashes and audits after all descendants have closed.
                # The owner can choose to retain the byte-identical graph for replay.
                if not args.keep_graph:
                    for item in graph["parts"]:
                        path = Path(item["path"])
                        plan.require(plan.stamp(path) == item["stat"], "Graph changed before cleanup.")
                        path.unlink()


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, process_receipt)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "output", "library", "source_lock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--keep-graph", action="store_true")
    run(parser.parse_args())
