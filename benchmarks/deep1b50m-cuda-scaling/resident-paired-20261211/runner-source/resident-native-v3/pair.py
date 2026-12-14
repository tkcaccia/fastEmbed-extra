"""Run and audit one resident Deep1B 50M scaling allocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import time

import numpy as np

import run as study
from score import order, read_array, score


N = 50_000_000
DIMS = 96
K = 30
SEED = 42
ARM = ("native", "nvidia")
STAGES = ("knn", "pca", "umap", "tsne")
BUNDLE = Path(__file__).resolve().parent
EXACT = BUNDLE / "exact-50m.csv"
EXACT_SHA256 = "9e8877f168375d921d0e35dd931a4d397019c134958933c0e93f927d32fe3c83"
PREFIX_SHA256 = "31f974fbc76702e06cd07fb639f313440313745ff2870d20c54d6d0a13c61890"


def cpu_mask():
    physical = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        node = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        package, core = ((node / name).read_text().strip()
                         for name in ("physical_package_id", "core_id"))
        physical.setdefault((package, core), cpu)
    if len(physical) < 8:
        raise RuntimeError("Eight distinct physical CPU cores are required")
    return list(physical.values())[:8]


def devices(output, gpu_count, hardware):
    raw = study.command("nvidia-smi",
        "--query-gpu=uuid,name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits")
    records = [tuple(field.strip() for field in line.split(",")) for line in raw.splitlines()]
    model, minimum, capability = (
        ("RTX PRO 6000", 90, "12.0") if hardware == "rtx-pro-6000"
        else ("H200", 128, "9.0")
    )
    if (len(records) != gpu_count or len({row[0] for row in records}) != gpu_count
            or any(len(row) != 5 or model not in row[1]
                   or int(row[2]) < minimum * 1024 or row[4] != capability for row in records)):
        raise RuntimeError(f"Expected {gpu_count} CUDA devices of model {model}")
    if study.processes():
        raise RuntimeError("The assigned CUDA devices are occupied before the benchmark")
    (output / "devices.csv").write_text(raw + "\n")
    (output / "gpu-topology.txt").write_text(
        study.command("nvidia-smi", "topo", "-m") + "\n")
    (output / "cpu.txt").write_text(study.command("lscpu") + "\n")
    return [row[0] for row in records]


def interrupt():
    if study.STOP:
        raise InterruptedError("The paired comparison received a stop request")


def checksum_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for raw in iter(lambda: stream.read(2**24), b""):
            interrupt()
            digest.update(raw)
    return digest.hexdigest()


def file_identity(path):
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def seal_local_file(path):
    path.chmod(0o444)
    # Mark completed files so a later write is detectable even on coarse timestamp clocks.
    os.utime(path, ns=(path.stat().st_atime_ns, 0))
    return file_identity(path)


def initialization(path, n, tsne=False):
    rng = np.random.default_rng(SEED)
    digest = hashlib.sha256()
    with path.open("xb") as out:
        for first in range(0, n, 262144):
            interrupt()
            shape = (min(262144, n-first), 2)
            if tsne:
                data = rng.standard_normal(shape, dtype=np.float32)
                data *= 1e-4
            else:
                data = rng.random(shape, dtype=np.float32)
                data *= 20
                data -= 10
            payload = data.astype("<f4", copy=False).tobytes()
            digest.update(payload)
            out.write(payload)
    return digest.hexdigest()


def input_plan(work, output, n, receipt):
    interrupt()
    full = n == N
    start = time.monotonic()
    path = work / "input.f32"
    sha = study.allocate_input(path, n, receipt)
    staging_seconds = time.monotonic() - start
    rows = list(receipt["evaluation_rows"]) if full else sorted(
        random.Random(42030).sample(range(1, n + 1), 2000))
    audits = sorted(study.neighbors(EXACT)) if full else sorted(
        random.Random(20261124).sample(range(1, n + 1), 128))
    if (len(set(rows)) != 2000 or len(set(audits)) != 128
            or min(rows) < 1 or max(rows) > n):
        raise ValueError("Incompatible sealed evaluation rows")
    audit_csv = work / "audit-rows.csv"
    audit_csv.write_text("row\n" + "".join(f"{row}\n" for row in audits))
    init = work / "init.f32"
    tsne_init = work / "tsne-init.f32"
    start = time.monotonic()
    init_sha = initialization(init, n)
    tsne_init_sha = initialization(tsne_init, n, tsne=True)
    init_seconds = time.monotonic() - start
    info = dict(n=n, dimensions=DIMS, k=K, seed=SEED, epochs=200 if full else 8,
                input_sha256=sha, init_sha256=init_sha, tsne_init_sha256=tsne_init_sha,
                input_stage_seconds=staging_seconds,
                common_initialization_seconds=init_seconds,
                evaluation_rows=rows, audit_queries=audits, distance="euclidean")
    study.json_write(output / "input.json", info)
    return dict(info, input=str(path), input_identity=seal_local_file(path),
                init=str(init), init_identity=seal_local_file(init), audit_rows=audits,
                tsne_init=str(tsne_init), tsne_init_identity=seal_local_file(tsne_init),
                audit_csv=str(audit_csv), work=str(work))


def case_plan(config, arm, stage, device_ids, physical):
    plan = dict(config, implementation=arm, method=stage, stage=stage,
                storage="resident", features=DIMS, rows=config["n"], gpu_count=len(device_ids),
                cpu_threads=8, knn_host_workers=2, worker_cpu_ids=physical,
                versions=dict(cuml="26.12.00", cuvs="26.12.00"),
                source_lock=(BUNDLE / "source-lock.tsv").read_text(),
                knn_prefix=str(Path(config["work"]) / "native-graph"))
    if arm == "native":
        plan["audit_rows"] = config["audit_csv"]
    return plan


def layout_checks(path, config, output):
    data = read_array(path, config["n"], 2)
    low = np.full(2, np.inf)
    high = np.full(2, -np.inf)
    for first in range(0, len(data), 262144):
        interrupt()
        block = data[first:first + 262144]
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite coordinates in the full output")
        low = np.minimum(low, block.min(axis=0))
        high = np.maximum(high, block.max(axis=0))
    if np.any(high <= low):
        raise ValueError("A layout coordinate has zero extent")
    rows = np.asarray(config["evaluation_rows"]) - 1
    x = read_array(Path(config["input"]), config["n"], DIMS)
    quality = score(data, rows, order(x[rows]), k=K)
    np.save(output / "evaluation-layout.npy", data[rows])
    info = dict(quality, rows=len(data), dimensions=2, all_finite=True,
                coordinate_min=low.tolist(), coordinate_max=high.tolist(),
                sha256=checksum_file(path), bytes=path.stat().st_size)
    study.json_write(output / "quality.json", info)
    study.log(dict(case=output.name, audit="all_row_layout", fit_shape=config["n"],
                   **info))
    return info


def arm_run(arm, methods, config, visible, physical, out, deadline, outcomes):
    work = Path(config["work"])
    outcomes[arm] = {}
    states = outcomes[arm]
    for stage in methods:
        interrupt()
        if stage in ("umap", "tsne") and states.get("knn") != "pass":
            states[stage] = "blocked_knn"
            continue
        device_ids = visible[:1] if arm == "nvidia" and stage in ("umap", "tsne") else visible
        plan = case_plan(config, arm, stage, device_ids, physical)
        directory = work / f"{arm}-{stage}"
        published = out / directory.name
        outcomes[arm][stage] = "running"
        try:
            scoped_inputs = ("input", "init", "tsne_init")
            if any(file_identity(Path(config[name])) != config[f"{name}_identity"]
                   for name in scoped_inputs):
                raise ValueError("A validated staged input or initializer changed")
            result, = study.supervise(directory, [(stage, plan, device_ids)],
                "fit_call_peak_and_full_worker_peaks", deadline, out)
            if any(file_identity(Path(config[name])) != config[f"{name}_identity"]
                   for name in scoped_inputs):
                raise ValueError("A staged input or initializer changed during the worker")
            if stage == "knn":
                sampled = study.neighbors(directory / "neighbors.csv")
                if set(sampled) != set(config["audit_queries"]):
                    raise ValueError("Returned audit queries differ from the sealed selection")
                if config["n"] == N:
                    study.audit(directory, EXACT, N, published, config["audit_queries"][1::2])
            else:
                layout = Path(result.get("layout_path", directory / "layout.f32"))
                quality = layout_checks(layout, config, published)
                if result.get("layout_sha256", quality["sha256"]) != quality["sha256"]:
                    raise RuntimeError("Independent layout audit disagrees with worker checksum")
                if config["n"] == N:
                    info = study.transfer_graph(layout, published / "layout.f32", deadline)
                    if (info["sha256"], info["bytes"]) != (quality["sha256"], quality["bytes"]):
                        raise RuntimeError("Layout publication checksum or length differs")
                    study.json_write(published / "layout-receipt.json", info)
            outcomes[arm][stage] = "pass"
        except study.CleanupUnverified:
            outcomes[arm][stage] = "cleanup_unverified"
            raise
        except Exception as error:
            outcomes[arm][stage] = "failed"
            published.mkdir(exist_ok=True)
            study.json_write(published / "comparison-error.json",
                             dict(error=f"{type(error).__name__}: {error}"))
    return all(value == "pass" for value in states.values())


def configure(args):
    if len(study.neighbors(EXACT)) != 128 or checksum_file(EXACT) != EXACT_SHA256:
        raise ValueError("The exact KNN reference differs from the 50M receipt")
    data = json.loads(args.input_receipt.read_text())
    if (data["rows"], data["dimensions"], data["prefix_sha256"]) != (N, DIMS, PREFIX_SHA256):
        raise ValueError("Expected the frozen mod10 50M input selection")
    args.output.mkdir(parents=True)
    for name in ("source-lock.tsv", "SHA256SUMS"):
        shutil.copyfile(BUNDLE / name, args.output / name)
    if runtime := os.environ.get("NATIVE_RUNTIME_RECEIPT"):
        shutil.copyfile(runtime, args.output / "runtime.sha256")
    shutil.copyfile(args.input_receipt, args.output / "source-input-receipt.json")
    visible = devices(args.output, args.gpu_count, args.hardware)
    physical = cpu_mask()
    study.json_write(args.output / "protocol.json", dict(gpus=visible, cpu_ids=physical,
        row_limit=N, quality_rows=2000, audit_queries=128, holdout_queries=64,
        seed=SEED, epochs=200, qualification_epochs=8, k=K, recall_target_native=.99,
        graph="fuzzy", learning_rate=1, min_dist=.1, spread=1, negative_sample_rate=5,
        arm=args.arm, image=os.environ["BENCHMARK_IMAGE"], hardware=args.hardware,
        requested_gpu_count=args.gpu_count, methods=args.methods, storage="resident",
        tsne_iterations=[250, 500], nvidia_tsne_devices=1, nvidia_umap_layout_devices=1,
        worker_ratio_threshold=1.20, max_trustworthiness_drop=.01, max_preservation_drop=.02,
        timing_scope="worker wall clock includes each workflow's import, export and audits"))
    return data, visible, physical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--deadline-seconds", type=int, required=True)
    parser.add_argument("--arm", choices=ARM, required=True)
    parser.add_argument("--gpu-count", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--hardware", choices=("rtx-pro-6000", "h200"), required=True)
    parser.add_argument("--methods", nargs="+", choices=STAGES, required=True)
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods) or args.methods != [
            method for method in STAGES if method in args.methods]:
        parser.error("Give distinct methods in benchmark execution order")
    if args.arm == "nvidia" and "tsne" in args.methods and (
            args.gpu_count != 1 or args.hardware != "h200"):
        parser.error("The 50M NVIDIA t-SNE run requires the single H200 arm")
    start = time.monotonic()
    deadline = start + args.deadline_seconds
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, study.stop)
    receipt, visible, physical = configure(args)
    phases = {}
    outcome = "incomplete"
    try:
        for name, n in (("qualification", 1_000_000), ("full", N)):
            work, output = args.work / name, args.output / name
            work.mkdir(parents=True)
            output.mkdir()
            config = input_plan(work, output, n, receipt)
            cases = phases.setdefault(name, {})
            passed = arm_run(args.arm, args.methods, config, visible, physical,
                             output, deadline, cases)
            if name == "qualification" and not any(
                    value == "pass" for value in cases[args.arm].values()):
                break
            if name == "qualification":
                shutil.rmtree(work)
            else:
                outcome = "pass" if passed else "partial"
    except study.CleanupUnverified:
        outcome = "cleanup_unverified"
        raise
    finally:
        try:
            cleanup = outcome != "cleanup_unverified" and study.confirm_cleanup()
        except Exception:
            cleanup = False
        terminal = dict(
            status=outcome if cleanup else "cleanup_unverified", cleanup_verified=cleanup,
            cases=phases, wall_seconds=time.monotonic() - start)
        terminal_path = args.output / "terminal.json"
        study.json_write(terminal_path, terminal)
        terminal_digest = hashlib.sha256(terminal_path.read_bytes()).hexdigest()
        study.log(dict(record="allocation_terminal", sha256=terminal_digest,
                       **terminal))
        # The mount publishes closed objects asynchronously. Give it time to
        # commit the small terminal record after the last science worker exits.
        time.sleep(min(25, max(0, deadline - time.monotonic())))
    return 0 if outcome == "pass" and cleanup else 1


if __name__ == "__main__":
    raise SystemExit(main())
