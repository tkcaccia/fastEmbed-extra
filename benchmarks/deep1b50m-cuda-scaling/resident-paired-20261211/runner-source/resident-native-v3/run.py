"""Source-locked Deep1B speed, memory, and cleanup supervision for HF Jobs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import resource
import shutil
import signal
import struct
import subprocess
import sys
import time

BUNDLE = Path(__file__).resolve().parent
ROOT = Path("/tmp/fastembedr-h200-50m-v1")
K = 30
FILE_GRAPH_NAMES = ("knn.indices.u32", "knn.distances.f32")
EMBEDDING_STORAGE_ROUTES = ("resident", "file_backed")
EMBEDDING_ALL_ROUTES = (*EMBEDDING_STORAGE_ROUTES, "host_staged")
EMBEDDING_SEEDS = {1: 42, 2: 43, 3: 44}
STOP = False


class CleanupUnverified(RuntimeError):
    pass


def stop(signum, frame):
    global STOP
    STOP = True


def json_write(path, value):
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(value, indent=2) + "\n")
    partial.replace(path)


def log(value):
    print(json.dumps(value), flush=True)


def command(*argv):
    return subprocess.check_output(argv, text=True, timeout=8).strip()


def processes():
    return command("nvidia-smi", "--query-compute-apps=pid",
                   "--format=csv,noheader,nounits")


def snapshot():
    output = command("nvidia-smi", "--query-gpu=uuid,memory.used,utilization.gpu",
                     "--format=csv,noheader,nounits")
    return [(gpu.strip(), int(memory), int(usage))
            for gpu, memory, usage in csv.reader(output.splitlines())]


def owned_pids(group):
    rows = command("ps", "-eo", "pgid=,rss=").splitlines()
    return sum(int(rss) * 1024 for pgid, rss in (line.split() for line in rows)
               if int(pgid) == group)


def allocate_input(path, n, receipt):
    source = Path("/data/base.mod10.100000000.fbin")
    remaining = n * 96 * 4
    digest = hashlib.sha256()
    with source.open("rb") as stream, path.open("xb") as out:
        if struct.unpack("<II", stream.read(8)) != (100_000_000, 96):
            raise ValueError("Deep1B source header changed")
        while remaining:
            block = stream.read(min(remaining, 2**24))
            if not block or STOP:
                raise RuntimeError("Incomplete input staging")
            digest.update(block)
            out.write(block)
            remaining -= len(block)
    observed = digest.hexdigest()
    if n == receipt["rows"] and observed != receipt["prefix_sha256"]:
        raise ValueError("Deep1B 50M SHA256 changed")
    return observed


def stage_evaluation(path, n, rows, receipt):
    if (n, 96, rows) != (receipt["rows"], receipt["dimensions"], receipt["evaluation_rows"]):
        raise ValueError("The build receipt uses a different evaluation selection")
    expected = len(rows) * 96 * 4
    with Path(os.environ["HF50M_EVALUATION_PAYLOAD"]).open("rb") as stream:
        payload = stream.read(expected + 1)
    if (len(payload) != expected
            or hashlib.sha256(payload).hexdigest() != receipt["evaluation_sha256"]):
        raise ValueError("The supplied evaluation features do not match the build receipt")
    with path.open("xb") as stream:
        stream.write(payload)
    return receipt["prefix_sha256"]


def stage_init(path, n, seed=42):
    rng = random.Random(seed)
    digest = hashlib.sha256()
    with path.open("xb") as out:
        for first in range(0, 2*n, 32768):
            if STOP:
                raise InterruptedError("Stopped while preparing initialization")
            count = min(32768, 2*n - first)
            block = struct.pack("<" + "f"*count,
                *(rng.uniform(-1e-4, 1e-4) for _ in range(count)))
            out.write(block)
            digest.update(block)
    return digest.hexdigest()


def release(workers):
    for worker in workers:
        if worker.poll() is None:
            try:
                os.killpg(worker.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for worker in workers:
        try:
            worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(worker.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            worker.wait(timeout=5)
    return confirm_cleanup(workers)


def confirm_cleanup(workers=()):
    for _ in range(6):
        try:
            if not processes() and all(not owned_pids(worker.pid) for worker in workers):
                return True
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            pass
        time.sleep(1)
    return False


def allocated_work_bytes(work):
    blocks = 0
    for directory, _, files in os.walk(work):
        for path in [Path(directory), *(Path(directory) / name for name in files)]:
            try:
                blocks += path.lstat().st_blocks
            except FileNotFoundError:
                # The sort worker can remove a temporary file between read and stat.
                continue
    return blocks * 512


def supervise(directory, plans, scope, deadline, output_root):
    if STOP or processes():
        raise RuntimeError("GPU admission failed")
    directory.mkdir()
    published = output_root / directory.name
    published.mkdir()
    workers, files = [], []
    maximum = call_ram = 0
    work = Path(plans[0][1]["work"])
    disk_baseline = allocated_work_bytes(work)
    disk_peak = disk_baseline
    sample_count = gpu_call_sum = gpu_process_sum = 0
    vram, call_vram, active = {}, {}, {}
    next_progress = 60
    gpu_telemetry_failures = gpu_samples_taken = 0
    failure = None
    idle_vram = {gpu: memory for gpu, memory, _ in snapshot()}
    start = time.monotonic()
    log(dict(case=directory.name, status="started", scope=scope))
    try:
        for label, plan, visible in plans:
            case = directory if len(plans) == 1 else directory / label
            case.mkdir(exist_ok=True)
            plan = dict(plan, case=str(case))
            if visible:
                plan["gpu_uuids"] = visible
            path = case / "plan.json"
            json_write(path, plan)
            stream = (case / "worker.log").open("x")
            files.append(stream)
            env = dict(os.environ)
            if visible:
                env["CUDA_VISIBLE_DEVICES"] = ",".join(visible)
            prefix = []
            if cpu_ids := plan.get("worker_cpu_ids"):
                prefix = ["taskset", "-c", ",".join(map(str, cpu_ids))]
            if plan.get("implementation") == "nvidia":
                env.pop("LD_LIBRARY_PATH", None)
                env.pop("PYTHONPATH", None)
                worker = [os.environ["NVIDIA_PYTHON"], str(BUNDLE / "nvidia/worker.py")]
            else:
                worker = ["Rscript", "--vanilla", str(BUNDLE / "native/fit.R")]
            workers.append(subprocess.Popen(
                [sys.executable, __file__, "--measure-worker", str(case / "rss-kib"),
                 *prefix, *worker, str(path)],
                stdout=stream, stderr=subprocess.STDOUT, env=env,
                start_new_session=True))
        samples = published / "telemetry.csv"
        with samples.open("x", buffering=1) as stream:
            writer = csv.writer(stream)
            writer.writerow(["elapsed_s", "phase", "ram_bytes", "gpu_uuid",
                             "vram_mib", "utilization_pct"])
            while True:
                running = [child for child in workers if child.poll() is None]
                if any(ch.poll() not in (None, 0) for ch in workers):
                    raise RuntimeError("Worker exited unsuccessfully")
                if not running:
                    break
                if STOP or time.monotonic() >= deadline:
                    raise TimeoutError("Internal deadline reached")
                ram = sum(owned_pids(child.pid) for child in running)
                in_call = ((directory / "call.active").exists() or
                           any(directory.glob("*/call.active")))
                maximum = max(maximum, ram)
                if sample_count % 10 == 0:
                    disk = allocated_work_bytes(work)
                    disk_peak = max(disk_peak, disk)
                sample_count += 1
                if in_call:
                    call_ram = max(call_ram, ram)
                try:
                    gpu_samples = snapshot()
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
                    gpu_samples = []
                    gpu_telemetry_failures += 1
                    if gpu_telemetry_failures == 1:
                        log(dict(case=directory.name, status="telemetry_interrupted",
                                 error=type(error).__name__))
                gpu_samples_taken += bool(gpu_samples)
                elapsed_now = time.monotonic() - start
                if elapsed_now >= next_progress:
                    log(dict(case=directory.name, status="working",
                             elapsed_s=round(elapsed_now, 1), ram_bytes=ram,
                             device_vram_mib={gpu: memory for gpu, memory, _ in gpu_samples},
                             device_utilization={gpu: use for gpu, _, use in gpu_samples}))
                    next_progress = elapsed_now + 60
                memory_sum = sum(row[1] for row in gpu_samples)
                gpu_process_sum = max(gpu_process_sum, memory_sum)
                if in_call:
                    gpu_call_sum = max(gpu_call_sum, memory_sum)
                for gpu, memory, use in gpu_samples:
                    vram[gpu] = max(vram.get(gpu, 0), memory)
                    if in_call:
                        call_vram[gpu] = max(call_vram.get(gpu, 0), memory)
                        active[gpu] = active.get(gpu, 0) + (use > 0)
                    writer.writerow([time.monotonic()-start,
                        "fit" if in_call else "outside_fit", ram, gpu, memory, use])
                time.sleep(0.25 if plans[0][1]["n"] < 1_000_000 else 1)
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
    finally:
        for file in files:
            file.close()
        clean = release(workers)
    elapsed = time.monotonic()-start
    disk_final = allocated_work_bytes(work)
    disk_peak = max(disk_peak, disk_final)
    cases = [directory] if len(plans) == 1 else [directory / x[0] for x in plans]
    peaks = [int(p.read_text().splitlines()[-1]) * 1024 for case in cases
             if (p := case / "rss-kib").exists() and
             p.read_text().splitlines() and p.read_text().splitlines()[-1].isdigit()]
    results = []
    for case in cases:
        dest = published if case == directory else published / case.name
        dest.mkdir(exist_ok=True)
        for name in ["plan.json", "worker.log", "result.json", "neighbors.csv",
                     "screen-progress.json", "phase", "phases.tsv"]:
            path = case / name
            if path.exists():
                shutil.copyfile(path, dest / name)
        if (case / "result.json").exists():
            results.append(json.loads((case / "result.json").read_text()))
    expected_devices = set(uuid for _, plan, visible in plans
                           if plan["method"] not in ("reference", "import_knn")
                           for uuid in visible)
    work_evidence = {gpu: "sampled_utilization" for gpu in expected_devices
                     if active.get(gpu, 0)}
    if len(results) == 1:
        result = results[0]
        work = result.get("per_device_work")
        if (isinstance(work, list) and len(work) == len(expected_devices)
                and all(isinstance(value, (int, float)) and value > 0 for value in work)):
            for gpu in expected_devices:
                work_evidence.setdefault(gpu, "native_work_counter_present")
        if len(expected_devices) == 1 and "cuda" in result["actual_backend"].lower():
            gpu = next(iter(expected_devices))
            if vram.get(gpu, 0) > idle_vram[gpu]:
                work_evidence.setdefault(gpu, "native_backend_and_worker_vram")
            if (result.get("optimizer") == "fft_grid_cuda_cufft"
                    and result.get("stage_seconds", {}).get("graph_visit", 0) > 0):
                work_evidence.setdefault(gpu, "native_cuda_fft_stage_record")
    if failure is None and expected_devices - work_evidence.keys():
        failure = "Whole-fit GPU activity evidence is missing for a requested device"
    status = "pass" if clean and failure is None and len(results) == len(cases) else "failed"
    attempt = dict(status=status, error=failure, cleanup_verified=clean,
        case=directory.name, scope=scope, process_seconds=elapsed,
        peak_group_ram_bytes=maximum, peak_worker_rss_bytes=peaks,
        work_disk_baseline_bytes=disk_baseline, peak_work_disk_bytes=disk_peak,
        work_disk_final_bytes=disk_final,
        sampled_fit_ram_bytes=call_ram, peak_device_vram_mib=vram,
        sampled_fit_vram_mib=call_vram, sampled_fit_vram_sum_mib=gpu_call_sum,
        sampled_process_vram_sum_mib=gpu_process_sum, gpu_active_fit_samples=active,
        gpu_samples_taken=gpu_samples_taken, gpu_telemetry_failures=gpu_telemetry_failures,
        idle_device_vram_mib=idle_vram, device_activity_evidence=work_evidence)
    json_write(published / "attempt.json", attempt)
    log(attempt)
    if status != "pass":
        for case in cases:
            path = case / "worker.log"
            if path.exists():
                print(path.read_text(errors="replace")[-3000:], flush=True)
        if not clean:
            raise CleanupUnverified(f"{directory.name} left uncertain worker ownership")
        raise RuntimeError(f"{directory.name} failed")
    return results


def neighbors(path):
    result = {}
    with path.open(newline="") as stream:
        for entry in csv.DictReader(stream):
            row = int(entry["row"])
            values = result.setdefault(row, [])
            assert int(entry["rank"]) == len(values)+1
            values.append(int(entry["neighbor"]))
    assert all(len(set(values)) == K and row not in values
               for row, values in result.items())
    return {row: set(values) for row, values in result.items()}


def audit(case, reference, n, destination, holdout=None):
    expected = neighbors(reference)
    observed = neighbors(case / "neighbors.csv")
    assert observed.keys() == expected.keys()
    recalls = {row: len(observed[row] & ids)/K
               for row, ids in expected.items()}
    assert all(all(1 <= key <= n for key in ids) for ids in observed.values())
    record = dict(queries=len(recalls), reference_rows=n, k=K,
                  reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                  mean_recall=sum(recalls.values())/len(recalls),
                  min_recall=min(recalls.values()))
    if holdout is not None:
        record["holdout_queries"] = len(holdout)
        record["holdout_recall"] = sum(recalls[row] for row in holdout)/len(holdout)
    json_write(destination / "recall.json", record)
    log(dict(case=case.name, **record))
    return record


def transfer_graph(source, target, deadline):
    digest = hashlib.sha256()
    tick = time.monotonic()
    with source.open("rb") as stream, target.open("xb") as out:
        while block := stream.read(2**24):
            if STOP or time.monotonic() >= deadline:
                raise TimeoutError("Stopped transferring the precomputed graph")
            digest.update(block)
            out.write(block)
    return dict(sha256=digest.hexdigest(), bytes=target.stat().st_size,
                seconds=time.monotonic()-tick)


def fixed_embedding_graph(args, local, receipt, deadline, dest, *, file_graph=None):
    shared = dest.parent / "embedding-graphs" / args.graph
    payload = shared / "graph.rds"
    source = dict(data_sha256=receipt["prefix_sha256"],
                  source_lock=(BUNDLE / "source-lock.tsv").read_text())
    proof = None
    checked_files = {}
    origin = "audited_one_gpu_resident_cagra"
    if args.stage == "graph":
        path = dest / "resident/knn"
        audited = json.loads((path / "recall.json").read_text())
        attempt = json.loads((path / "attempt.json").read_text())
        if (attempt["status"] != "pass" or not attempt["cleanup_verified"]
                or min(audited["mean_recall"], audited["holdout_recall"]) <= .99):
            raise ValueError("The producer graph lacks accepted exact recall")
        proof = dict(producer=dest.name, **audited)
    if args.own_graph:
        tick = time.monotonic()
        digest = hashlib.sha256()
        with local.open("rb") as stream:
            while block := stream.read(2**24):
                if STOP or time.monotonic() >= deadline:
                    raise TimeoutError("Stopped while verifying the local resident graph")
                digest.update(block)
        json_write(dest / "embedding-graph.json", dict(
            sha256=digest.hexdigest(), bytes=local.stat().st_size,
            seconds=time.monotonic()-tick, **source, graph=args.graph,
            origin="audited_same_job_resident_cagra"))
        return
    if args.gpu_count == 1 and args.stage != "embedding":
        shared.mkdir(parents=True)
        verified = transfer_graph(local, payload, deadline)
        json_write(shared / "identity.json", dict(verified, **source, knn_audit=proof))
    else:
        identity = json.loads((shared / "identity.json").read_text())
        if any(identity.get(key) != value for key, value in source.items()):
            raise ValueError("The shared graph uses a different source or input")
        proof = identity.get("knn_audit")
        if identity.get("origin") == "audited_imported_file_cagra":
            if args.stage != "embedding" or not proof or not all(
                    proof.get(key) for key in ("source_lock", "install_receipt_sha256",
                                               "graph_receipt_sha256")):
                raise ValueError("The imported graph lacks separate producer provenance")
            origin = identity["origin"]
        if args.stage == "embedding":
            exact = hashlib.sha256((BUNDLE / "exact-50m.csv").read_bytes()).hexdigest()
            if (not proof or (proof["reference_rows"], proof["k"], proof["queries"],
                    proof["holdout_queries"], proof["reference_sha256"]) != (
                    50_000_000, K, 128, 64, exact)
                    or min(proof["mean_recall"], proof["holdout_recall"]) <= .99):
                raise ValueError("The shared graph lacks a matched exact-reference audit")
        if local is None:
            verified = dict(sha256=identity["sha256"], bytes=identity["bytes"], seconds=0)
        else:
            verified = transfer_graph(payload, local, deadline)
            if any(identity[key] != verified[key] for key in ("sha256", "bytes")):
                raise ValueError("The shared graph failed its transfer checksum")
        if file_graph is not None:
            expected = identity.get("file_graph", {})
            if origin != "audited_imported_file_cagra" or set(expected) != set(FILE_GRAPH_NAMES):
                raise ValueError("File-backed embeddings need an audited pair of KNN sidecars")
            for name in FILE_GRAPH_NAMES:
                received = transfer_graph(shared / name, file_graph / name, deadline)
                if (received["bytes"] != receipt["rows"] * K * 4
                        or any(received[field] != expected[name][field]
                               for field in ("sha256", "bytes"))):
                    raise ValueError(f"KNN sidecar failed its transfer checksum: {name}")
                checked_files[name] = received
    result = dict(verified, **source, graph=args.graph, origin=origin, knn_audit=proof)
    if checked_files:
        result["file_graph"] = checked_files
    json_write(dest / "embedding-graph.json", result)


def tune_knn(base, reference, rows, work, visible, deadline, dest):
    output = dest / "knn-screen"
    output.mkdir()
    calibration = set(rows[::2])
    config_exact = work / "exact-knn-screen.csv"
    with reference.open(newline="") as source, config_exact.open("w", newline="") as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(row for row in reader if int(row["row"]) in calibration)
    plan = dict(base, method="screen", storage="file_backed",
                exact=str(config_exact), work=str(work))
    result, = supervise(work / "knn-screen", [("screen", plan, visible)],
                        "screen", deadline, output)
    selected = result["selected"]
    json_write(dest / "knn-settings.json",
               dict(selected=selected, screen_rows=sorted(calibration),
                    final_holdout_rows=rows[1::2]))
    if selected["status"] not in ("target_met", "incumbent_kept"):
        raise ValueError("CAGRA screening did not verify settings above 0.99 recall")
    if result["results"] and any(row["timing_scope"] != "native_search"
            for row in result["results"] if row["status"] == "success"):
        raise ValueError("CAGRA tuning requires the native search clock")
    params = selected["params"]
    return params["width"], params["queue"], rows[1::2]


KNN_STORAGE_ROUTES = ("resident", "host_staged", "file_backed")
PCA_STORAGE_ROUTES = ("resident", "file_backed")


def pca_route_order(args):
    if args.pca_storage == "both":
        return PCA_STORAGE_ROUTES[::-1] if args.pca_repetition == 2 else PCA_STORAGE_ROUTES
    return (args.pca_storage,)


def storage_case_plan(args, base, repeat, storage, work):
    return dict(base, method="knn", storage=storage, work=str(work),
                knn_storage_study=True, width=args.width, queue=args.queue,
                batch_rows=args.storage_batch_rows,
                configured_cap_bytes=args.knn_cap_gib * 2**30,
                repeat=repeat, retain_graph=False,
                overlap_upload=getattr(args, "knn_overlap_upload", False),
                worker_cpu_ids=args.worker_cpu_ids)


def storage_repetitions(args):
    first = args.storage_first_repeat
    return range(first, first + args.storage_repeats)


def knn_storage_order(args, repeat):
    offset = (repeat - 1) % len(KNN_STORAGE_ROUTES)
    rotated = KNN_STORAGE_ROUTES[offset:] + KNN_STORAGE_ROUTES[:offset]
    requested = args.knn_storage_route or KNN_STORAGE_ROUTES
    return [route for route in rotated if route in requested]


def knn_storage_trial(args, visible, base, reference, rows, work, deadline,
                      dest, outcomes):
    """Run matched full-output KNN cells using the same reference and cap."""
    if len(rows) != 128 or len(set(rows)) != 128 or rows != sorted(rows):
        raise ValueError("Storage study requires 128 ordered independent queries")
    if len(args.worker_cpu_ids) != args.knn_host_workers:
        raise ValueError("Storage study requires a fixed host CPU affinity")
    holdout = rows[1::2]
    for repeat in storage_repetitions(args):
        for storage in knn_storage_order(args, repeat):
            arm = f"{storage}-r{repeat:02d}"
            states = outcomes.setdefault(arm, {})
            if STOP or time.monotonic() >= deadline:
                states["knn"] = "deadline"
                continue
            case = work / arm / "knn"
            output = dest / arm
            case.parent.mkdir()
            output.mkdir()
            plan = storage_case_plan(args, base, repeat, storage, case.parent)
            try:
                supervise(case, [("knn", plan, visible)], storage, deadline, output)
                recall = audit(case, reference, base["n"], output / "knn", holdout)
                good = min(recall["mean_recall"], recall["holdout_recall"]) > .99
                states["knn"] = "pass" if good else "recall_miss"
            except CleanupUnverified:
                states["knn"] = "cleanup_unverified"
                raise
            except Exception as exc:
                states["knn"] = "failed"
                json_write(output / "knn-error.json",
                           dict(error=f"{type(exc).__name__}: {exc}"))
                if processes():
                    raise CleanupUnverified("GPU cleanup verification failed") from exc


def embedding_routes(args):
    requested = args.embedding_storage
    if requested == "both":
        routes = EMBEDDING_STORAGE_ROUTES
        return routes[::-1] if args.embedding_repetition == 2 else routes
    if requested == "all":
        offset = (args.embedding_repetition or 1) - 1
        return EMBEDDING_ALL_ROUTES[offset:] + EMBEDDING_ALL_ROUTES[:offset]
    return (requested,)


def trial(args, visible, receipt, deadline, dest, outcomes):
    pilot = args.stage == "pilot"
    n = 500_000 if pilot else 50_000_000
    work = ROOT / dest.name
    work.mkdir(parents=True)
    input_path = work / "input.f32"
    tick = time.monotonic()
    if args.stage != "embedding":
        digest = allocate_input(input_path, n, receipt)
    init = work / "tsne-init.f32"
    repeat = args.embedding_repetition
    seed = EMBEDDING_SEEDS.get(repeat, 42)
    init_hash = None
    if args.stage not in ("screen", "graph", "knn-storage", "pca") and not args.tune_knn:
        init_hash = stage_init(init, n, seed)
    rng = random.Random(20261124)
    reference = BUNDLE / "exact-50m.csv"
    if pilot:
        rows = sorted(rng.sample(range(1, n+1), 128))
    else:
        rows = sorted(neighbors(reference))
        if len(rows) != 128:
            raise ValueError("The exact reference must contain 128 fixed rows")
    sample = work / "audit-rows.csv"
    sample.write_text("row\n" + "\n".join(map(str, rows)) + "\n")
    base = dict(n=n, input=str(input_path), init=str(init), audit_rows=str(sample),
        eval_rows=sorted(rng.sample(range(1, n+1), 2000)),
        cpu_threads=8, knn_host_workers=args.knn_host_workers,
        gpu_count=len(visible), epochs=8 if pilot else 100,
        early=2 if pilot else 20, normal=6 if pilot else 80,
        pca_float32=args.pca_float32 or args.stage == "pca")
    staged = {}
    if args.stage == "embedding":
        quality = work / "evaluation.f32"
        digest = stage_evaluation(quality, n, base["eval_rows"], receipt)
        base["evaluation_input"] = str(quality)
        staged = dict(feature_staging="fixed_evaluation_rows",
                      feature_staging_bytes=quality.stat().st_size,
                      evaluation_sha256=receipt["evaluation_sha256"])
    json_write(dest / "input.json", dict(rows=n, columns=96,
        prefix_sha256=digest, staging_seconds=time.monotonic()-tick,
        original_reference_sha256=receipt["source_sha256"], exact_rows=rows, **staged))
    if args.stage == "pca":
        base.update(pca_repetition=args.pca_repetition, pca_route_order=pca_route_order(args))
    if repeat is not None:
        base.update(embedding_repetition=repeat, embedding_seed=seed,
                    embedding_route_order=embedding_routes(args),
                    tsne_init_sha256=init_hash)
    json_write(dest / "experiment.json", base)
    if args.stage == "knn-storage":
        knn_storage_trial(args, visible, base, reference, rows, work, deadline,
                          dest, outcomes)
        return
    if args.stage == "pca":
        for storage in pca_route_order(args):
            route = work / storage
            route.mkdir()
            output = dest / storage
            output.mkdir()
            plan = dict(base, method="pca", storage=storage, work=str(route),
                        worker_cpu_ids=args.worker_cpu_ids, pca_chunk_rows=131_072)
            try:
                supervise(route / "pca", [("pca", plan, visible)], storage, deadline, output)
            except Exception:
                outcomes[storage] = {"pca": "failed"}
                raise
            outcomes[storage] = {"pca": "pass"}
        return
    if args.stage == "screen":
        plan = dict(base, method="screen", storage="file_backed",
            exact=str(reference), work=str(work), worker_cpu_ids=args.worker_cpu_ids)
        result, = supervise(work / "screen", [("screen", plan, visible)],
                            "screen", deadline, dest)
        status = result["selected"]["status"]
        outcomes["screen"] = {"screen": "pass"
                              if status in ("target_met", "incumbent_kept") else status}
        return
    if pilot:
        ref = work / "reference"
        plan = dict(base, method="reference", storage="file_backed",
                    gpu_count=0, work=str(work))
        supervise(ref, [("exact_reference", plan, None)], "cpu_exact",
                  deadline, dest)
        reference = ref / "neighbors.csv"

    width, queue = args.width, args.queue
    holdout = None
    routes = [("resident", ("knn", "pca", "tsne", "umap")),
              ("file_backed", ("knn",))]
    if args.stage == "graph":
        routes = [("resident", ("knn",))]
        holdout = rows[1::2]
    elif args.stage == "embedding":
        selected = embedding_routes(args)
        for storage in selected:
            (work / storage).mkdir()
        resident_graph = next((work / route / "graph.rds"
                               for route in EMBEDDING_ALL_ROUTES
                               if route in selected and route != "file_backed"), None)
        fixed_embedding_graph(args, resident_graph, receipt, deadline, dest,
            file_graph=work / "file_backed" if "file_backed" in selected else None)
        routes = [(storage, ("umap",) if storage == "host_staged" else ("tsne", "umap"))
                  for storage in selected]
    if args.tune_knn:
        width, queue, holdout = tune_knn(
            base, reference, rows, work, visible, deadline, dest)
        routes = [("resident", ("knn",)), ("file_backed", ("knn",)),
                  ("resident", ("umap",))]
    for storage, methods in routes:
        output = dest / storage
        output.mkdir(exist_ok=True)
        route = work / storage
        route.mkdir(exist_ok=True)
        outcomes.setdefault(storage, {})
        produce_graph = args.stage != "embedding" and (
            args.gpu_count == 1 or args.own_graph)
        if (not pilot and storage == "resident" and not produce_graph
                and args.stage != "embedding"):
            try:
                fixed_embedding_graph(args, route / "graph.rds", receipt,
                                      deadline, dest)
            except (OSError, ValueError, TimeoutError) as exc:
                json_write(dest / "embedding-graph-error.json", dict(error=str(exc)))
                if args.stage == "embedding":
                    raise
        for method in methods:
            states = outcomes[storage]
            if STOP or time.monotonic() >= deadline:
                states[method] = "deadline"
                continue
            if method in ("tsne", "umap"):
                if pilot and states["knn"] != "pass":
                    states[method] = "blocked_by_knn"
                    continue
                if not pilot and not (dest / "embedding-graph.json").is_file():
                    states[method] = "blocked_by_embedding_graph"
                    continue
            plan = dict(base, storage=storage, method=method, work=str(route),
                        width=width, queue=queue,
                        retain_graph=(storage == "resident" and
                                      (pilot or produce_graph)))
            if args.stage == "embedding":
                plan["worker_cpu_ids"] = args.worker_cpu_ids
                if storage == "host_staged":
                    plan["embedding_graph"] = str(resident_graph)
            case = route / method
            try:
                supervise(case, [(method, plan, visible)],
                    storage, deadline, output)
                if method == "knn":
                    recall = audit(case, reference, n, output / method, holdout)
                    missed = recall["mean_recall"] < 0.99 if holdout is None else (
                        min(recall["mean_recall"], recall["holdout_recall"]) <= 0.99)
                    if missed:
                        states[method] = "recall_miss" if not pilot else "pilot_recall_miss"
                        continue
                states[method] = "pass"
                if (method == "knn" and storage == "resident"
                        and not pilot and produce_graph):
                    try:
                        fixed_embedding_graph(args, route / "graph.rds", receipt,
                                              deadline, dest)
                    except (OSError, ValueError, TimeoutError) as exc:
                        json_write(dest / "embedding-graph-error.json", dict(error=str(exc)))
            except Exception as exc:
                states[method] = "failed"
                json_write(output / (method + "-error.json"),
                           dict(error=f"{type(exc).__name__}: {exc}"))
                if isinstance(exc, CleanupUnverified):
                    raise
                if processes():
                    raise CleanupUnverified("GPU cleanup verification failed") from exc
                if args.stage == "embedding":
                    raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "screen", "full", "graph",
                                          "embedding", "knn-storage", "pca"))
    parser.add_argument("gpu_count", type=int, choices=(1, 2, 4, 8))
    parser.add_argument("attempt")
    parser.add_argument("minutes", type=int)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--queue", type=int, default=384)
    parser.add_argument("--graph", default="baseline-a1")
    parser.add_argument("--hardware", choices=("rtx-pro-6000", "h200"), default="rtx-pro-6000")
    parser.add_argument("--own-graph", action="store_true")
    parser.add_argument("--tune-knn", action="store_true")
    parser.add_argument("--knn-host-workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--pca-float32", action="store_true",
                        help="Require coordinated float32 PCA with native row receipts.")
    parser.add_argument("--pca-storage", choices=(*PCA_STORAGE_ROUTES, "both"), default="resident")
    parser.add_argument("--embedding-storage",
                        choices=(*EMBEDDING_ALL_ROUTES, "both", "all"), default="resident")
    parser.add_argument("--pca-repetition", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--embedding-repetition", type=int, choices=tuple(EMBEDDING_SEEDS))
    parser.add_argument("--storage-repeats", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--storage-first-repeat", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--knn-storage-route", choices=KNN_STORAGE_ROUTES, action="append")
    parser.add_argument("--knn-cap-gib", type=int, default=136)
    parser.add_argument("--storage-batch-rows", type=int, default=1024)
    parser.add_argument("--knn-overlap-upload", action="store_true")
    args = parser.parse_args()
    if args.stage != "pca" and (args.pca_storage != "resident" or args.pca_repetition != 1):
        parser.error("PCA storage and repetition controls require the PCA-only stage")
    if args.stage != "embedding" and (args.embedding_storage != "resident"
            or args.embedding_repetition is not None):
        parser.error("Embedding storage and repetition require the embedding-only stage")
    if args.storage_first_repeat + args.storage_repeats > 4:
        parser.error("The KNN cohort has repetitions 1 to 3")
    if args.knn_storage_route and (args.stage != "knn-storage"
            or len(set(args.knn_storage_route)) != len(args.knn_storage_route)):
        parser.error("Select each KNN storage route at most once in the KNN storage stage")
    if args.knn_overlap_upload and args.stage != "knn-storage":
        parser.error("Reference upload overlap requires the KNN storage stage")
    if args.knn_cap_gib < 1 or not 32 <= args.storage_batch_rows <= 4096:
        parser.error("Invalid common memory cap or query batch size")
    for name in (args.attempt, args.graph):
        if not name.isascii() or not name.replace("-", "").isalnum():
            parser.error("Use alphanumeric IDs with optional hyphens")
    if args.minutes < 1 or not 1 <= args.width <= 64 or not 31 <= args.queue <= 4096:
        parser.error("Invalid run minutes or CAGRA settings")
    if args.own_graph and args.stage != "full":
        parser.error("Only full runs can use their own audited 50M graph")
    if args.stage == "graph" and args.gpu_count != 1:
        parser.error("One allocated GPU produces the shared audited graph")
    if args.tune_knn and (not args.own_graph or args.gpu_count < 2):
        parser.error("KNN tuning requires a multi-GPU full run with its own graph")
    if (args.knn_host_workers == 2 and args.stage not in ("knn-storage", "screen")
            and args.gpu_count < 2):
        parser.error("Two KNN host workers require a storage comparison, screen, or multiple GPUs")
    started = time.monotonic()
    deadline = started + args.minutes * 60
    dest = Path("/results/deep1b50m-cuda-scaling") / f"{args.stage}-{args.gpu_count}gpu-{args.attempt}"
    dest.mkdir(parents=True)
    inventory = command("nvidia-smi",
        "--query-gpu=uuid,name,memory.total,driver_version",
        "--format=csv,noheader,nounits")
    (dest / "devices.csv").write_text(inventory + "\n")
    if args.stage in ("knn-storage", "screen", "pca", "embedding"):
        (dest / "gpu-topology.txt").write_text(command("nvidia-smi", "topo", "-m") + "\n")
    if (BUNDLE / "source-overlays.sha256").is_file():
        shutil.copyfile(BUNDLE / "source-overlays.sha256", dest / "source-overlays.sha256")
    shutil.copyfile(BUNDLE / "source-lock.tsv", dest / "source-lock.tsv")
    shutil.copyfile(BUNDLE / "SHA256SUMS", dest / "runner.sha256")
    shutil.copyfile(os.environ["HF50M_RUNTIME_RECEIPT"], dest / "runtime.sha256")
    if args.stage != "pilot":
        shutil.copyfile(BUNDLE / "exact-50m.csv", dest / "exact-50m.csv")
    affinity = sorted(os.sched_getaffinity(0))
    bound_stages = ("knn-storage", "screen", "pca", "embedding")
    host_workers = 8 if args.stage in ("pca", "embedding") else args.knn_host_workers
    args.worker_cpu_ids = affinity[:host_workers]
    if args.stage in bound_stages and len(args.worker_cpu_ids) != host_workers:
        raise RuntimeError("Allocation has too few host CPUs for the matched run")
    mem = {line.split(":")[0]: int(line.split()[1]) * 1024
           for line in Path("/proc/meminfo").read_text().splitlines()
           if line.startswith(("MemTotal:", "MemAvailable:", "SwapTotal:"))}
    json_write(dest / "host.json", dict(
        cpu_model=next(line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")),
        cpus_visible=len(affinity), platform=platform.platform(),
        worker_cpu_ids=args.worker_cpu_ids if args.stage in bound_stages else None,
        memory_bytes=mem, scratch_capacity_bytes=shutil.disk_usage(ROOT.parent).total))
    visible = [row.split(",", 1)[0].strip() for row in inventory.splitlines()]
    if len(visible) != args.gpu_count or len(set(visible)) != args.gpu_count:
        raise RuntimeError("Unexpected allocated GPU count")
    expected_model = {"rtx-pro-6000": "RTX PRO 6000", "h200": "H200"}[args.hardware]
    if any(expected_model not in row for row in inventory.splitlines()):
        raise RuntimeError(f"The study requires matched {expected_model} GPUs")
    if processes():
        raise RuntimeError("Unexpected pre-existing GPU work")
    receipt = json.loads(Path(os.environ["HF50M_INPUT_RECEIPT"]).read_text())
    outcomes = {}
    status = "incomplete"
    owned_cleanup_verified = True
    planned_storage_arms = [f"{route}-r{repeat:02d}"
                            for repeat in storage_repetitions(args)
                            for route in knn_storage_order(args, repeat)]
    try:
        trial(args, visible, receipt, deadline, dest, outcomes)
        expected = {
            "screen": {"screen"},
            "graph": {"resident"},
            "embedding": set(embedding_routes(args)),
            "knn-storage": set(planned_storage_arms),
        }.get(args.stage, {"resident", "file_backed"})
        if args.stage == "pca":
            expected = set(pca_route_order(args))
        good = outcomes.keys() == expected
        good &= all(state == "pass" for cases in outcomes.values()
                    for state in cases.values())
        if args.stage in ("graph", "embedding"):
            good &= (dest / "embedding-graph.json").is_file()
        status = "pass" if good else "incomplete"
    except CleanupUnverified:
        owned_cleanup_verified = False
        raise
    finally:
        cleaned = owned_cleanup_verified and not processes()
        record = dict(status=status if cleaned else "cleanup_unverified",
            cleanup_verified=cleaned, outcomes=outcomes, stage=args.stage,
            elapsed_seconds=time.monotonic()-started)
        if args.stage == "knn-storage":
            record["overlap_upload"] = args.knn_overlap_upload
            record["planned_storage_arms"] = planned_storage_arms
        json_write(dest / "terminal.json", record)
        log(record)
    return 0 if status == "pass" and cleaned else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--measure-worker":
        status = subprocess.call(sys.argv[3:])
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        Path(sys.argv[2]).write_text(f"{usage.ru_maxrss}\n")
        sys.exit(status if status >= 0 else 128-status)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    sys.exit(main())
