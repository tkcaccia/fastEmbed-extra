"""Run one resident NVIDIA reference stage of the Deep1B comparison."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
from time import perf_counter

import numpy as np

K = 30
WIDTH = K + 1
FEATURES = 96
BLOCK_ROWS = 65_536
NVIDIA_VERSION = "26.12.00"
UMAP_CONTROLS = dict(
    n_neighbors=WIDTH, n_components=2, metric="euclidean", min_dist=0.1,
    spread=1.0, learning_rate=1.0, repulsion_strength=1.0,
    negative_sample_rate=5, random_state=42, force_serial_epochs=False,
)


def stages(n):
    for first in range(0, n, BLOCK_ROWS):
        yield first, min(first + BLOCK_ROWS, n)


def iso_time():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, record):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent,
                                     prefix=".receipt-", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def check_hash(path, expected):
    if not isinstance(expected, str) or sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def check_identity(path, expected, digest):
    if expected is None:
        check_hash(path, digest)
        return
    info = path.stat()
    observed = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
    if expected != observed:
        raise ValueError(f"Validated local file changed: {path.name}")


def mapped(path, rows, cols, dtype):
    length = rows * cols * np.dtype(dtype).itemsize
    if path.stat().st_size != length:
        raise ValueError(f"Wrong extent for {path.name}: expected {length} bytes")
    return np.memmap(path, mode="r", dtype=dtype, shape=(rows, cols))


def resident(path, rows, cols, dtype):
    length = rows * cols * np.dtype(dtype).itemsize
    if path.stat().st_size != length:
        raise ValueError(f"Wrong extent for {path.name}: expected {length} bytes")
    return np.fromfile(path, dtype=dtype, count=rows * cols).reshape(rows, cols)


def load_plan(path):
    plan = json.loads(path.read_text())
    stage = plan.get("stage", plan.get("method"))
    n = plan.get("rows", plan.get("n"))
    features = plan.get("features", plan.get("dimensions"))
    if stage not in ("knn", "pca", "tsne", "umap") or type(n) is not int or n <= WIDTH:
        raise ValueError("Specify a benchmark operation and integer row count")
    if features != FEATURES or plan["epochs"] not in (8, 200):
        raise ValueError("Expected Deep1B float32 inputs and 8 or 200 epochs")
    if plan.get("storage", "resident") != "resident" or plan.get("seed", 42) != 42:
        raise ValueError("This worker requires resident storage and seed 42")
    work = (path.parent / plan.get("work", "work")).resolve(strict=True)
    output = (path.parent / plan.get("output", plan.get("case"))).resolve()
    if output.exists() and ((output / "result.json").exists()
                            or (output / "call.active").exists()):
        raise FileExistsError(f"Stage already has a record in {output}")
    output.mkdir(parents=True, exist_ok=True)
    queries = plan["audit_rows"]
    if (not isinstance(queries, list) or not queries
            or any(type(row) is not int or not 1 <= row <= n for row in queries)
            or len(set(queries)) != len(queries)):
        raise ValueError("audit_rows must contain distinct one-based rows")
    version = plan.get("versions", dict(cuml=NVIDIA_VERSION, cuvs=NVIDIA_VERSION))
    init = (path.parent / plan["init"]).resolve() if plan.get("init") else work / "init.f32"
    return plan, stage, n, work, output, queries, version, init


def numeric_version(value):
    return tuple(int(part) for part in str(value).split("+", 1)[0].split("."))


def runtime(stage, expected, requested):
    import cupy as cp
    import cuml
    import cuvs

    actual = dict(cuml=cuml.__version__, cuvs=cuvs.__version__, cupy=cp.__version__)
    for name in ("cuml", "cuvs"):
        if numeric_version(actual[name]) != numeric_version(expected[name]):
            raise ValueError(f"{name} version differs: {actual[name]} != {expected[name]}")
    if type(requested) is not int or requested not in (1, 2, 4, 8):
        raise ValueError("Requested CUDA device count must be 1, 2, 4 or 8")
    device_count = int(cp.cuda.runtime.getDeviceCount())
    needed = 1 if stage in ("tsne", "umap") else requested
    if device_count != needed or requested != needed:
        raise ValueError(f"{stage} needs exactly {needed} visible CUDA devices")
    devices = []
    for index in range(device_count):
        info = cp.cuda.runtime.getDeviceProperties(index)
        name = info["name"]
        devices.append(dict(id=index, name=name.decode() if isinstance(name, bytes) else name,
                            total_vram_bytes=int(info["totalGlobalMem"]),
                            compute_capability=f"{info['major']}.{info['minor']}"))
    return cp, dict(versions=actual, devices=devices, gpu_count=device_count,
                    cuda_driver=cp.cuda.runtime.driverGetVersion(),
                    cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                    visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))


@contextmanager
def active(output, stage):
    path = output / "call.active"
    with path.open("x") as stream:
        json.dump(dict(stage=stage, pid=os.getpid(), started_utc=iso_time()), stream)
    try:
        yield
    finally:
        path.unlink()


def normalize_neighborhood(ids, distances, first, n):
    rows = np.arange(first, first + len(ids), dtype=np.int64)
    if (np.any(ids < 0) or np.any(ids >= n)
            or not np.all(np.isfinite(distances)) or np.any(distances < 0)
            or np.any(distances[:, 1:] + 1e-6 < distances[:, :-1])):
        raise ValueError(f"Invalid ranks or distances near row {first + 1}")
    sorted_ids = np.sort(ids, axis=1)
    if np.any(sorted_ids[:, 1:] == sorted_ids[:, :-1]):
        raise ValueError(f"Repeated neighbor near row {first + 1}")
    needs_self = (ids[:, 0] != rows) | (distances[:, 0] != 0)
    if not np.any(needs_self):
        return ids, distances, 0, 0
    # cuML requires self first. cuVS ties may move it or leave it absent.
    changed_ids = ids[needs_self]
    changed_distances = distances[needs_self]
    matches = changed_ids == rows[needs_self, None]
    present = matches.any(axis=1)
    drop = np.where(present, matches.argmax(axis=1), WIDTH - 1)
    columns = np.arange(K)[None, :]
    keep = columns + (columns >= drop[:, None])
    result_ids, result_distances = ids.copy(), distances.copy()
    result_ids[needs_self, 0] = rows[needs_self]
    result_distances[needs_self, 0] = 0
    result_ids[needs_self, 1:] = np.take_along_axis(changed_ids, keep, axis=1)
    result_distances[needs_self, 1:] = np.take_along_axis(changed_distances, keep, axis=1)
    return result_ids, result_distances, int(present.sum()), int((~present).sum())


def graph_paths(work):
    return work / "nvidia.indices.i64", work / "nvidia.distances.f32"


def graph_export(cp, ids, distances, n, work, output, queries, on_device):
    paths = graph_paths(work)
    selected = {}
    normalized = inserted = 0
    hashes = [hashlib.sha256(), hashlib.sha256()]
    with tempfile.TemporaryDirectory(prefix=".knn-", dir=work) as temp:
        stage = [Path(temp) / path.name for path in paths]
        with stage[0].open("xb") as ids_out, stage[1].open("xb") as dist_out:
            for first, last in stages(n):
                ix, ds = ids[first:last], distances[first:last]
                if on_device:
                    ix, ds = cp.asnumpy(ix), cp.asnumpy(ds)
                ix, ds, moved_count, added_count = normalize_neighborhood(ix, ds, first, n)
                normalized += moved_count
                inserted += added_count
                for out, array, kind, digest in zip(
                        (ids_out, dist_out), (ix, ds), ("<i8", "<f4"), hashes):
                    data = np.ascontiguousarray(array, dtype=kind).tobytes()
                    out.write(data)
                    digest.update(data)
                for row in queries:
                    if first < row <= last:
                        selected[row] = ix[row - first - 1, 1:].copy()
            for stream in (ids_out, dist_out):
                stream.flush()
                os.fsync(stream.fileno())
        for src, dst in zip(stage, paths):
            os.link(src, dst)
    with (output / "neighbors.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("row", "rank", "neighbor"))
        for row in sorted(queries):
            writer.writerows((row, rank, int(index) + 1)
                             for rank, index in enumerate(selected[row], 1))
    files = {}
    for path, digest in zip(paths, hashes):
        path.chmod(0o444)
        os.utime(path, ns=(path.stat().st_atime_ns, 0))
        info = path.stat()
        files[path.name] = dict(sha256=digest.hexdigest(),
            identity=[info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns])
    return files, dict(normalized_existing_self=normalized, inserted_missing_self=inserted)


def knn_controls(plan, n):
    options = dict(n_clusters=32, overlap_factor=4, graph_degree=64,
                   intermediate_graph_degree=128, max_iterations=20,
                   termination_threshold=0.0001)
    requested = plan.get("knn_controls", {})
    if not isinstance(requested, dict) or requested.keys() - options.keys():
        raise ValueError("Unknown cuVS KNN controls")
    options.update(requested)
    if any(type(options[key]) is not int for key in options
           if key != "termination_threshold"):
        raise ValueError("cuVS KNN count controls must be integers")
    if not 1 <= options["overlap_factor"] < options["n_clusters"] <= n:
        raise ValueError("cuVS KNN requires more clusters than the overlap factor")
    if not WIDTH <= options["graph_degree"] <= options["intermediate_graph_degree"]:
        raise ValueError("Invalid cuVS graph degree controls")
    if options["max_iterations"] < 1 or not 0 <= options["termination_threshold"] < 1:
        raise ValueError("Invalid cuVS convergence controls")
    return options


def build_graph(cp, x, work, output, queries, input_hash, provenance, mode,
                options):
    from cuvs.common import MultiGpuResources
    from cuvs.neighbors import all_neighbors, nn_descent

    manifest = work / "nvidia.knn.json"
    if any(path.exists() for path in (*graph_paths(work), manifest)):
        raise FileExistsError("Existing NVIDIA graph outputs")
    native = {name: value for name, value in options.items()
              if name not in ("n_clusters", "overlap_factor")}
    params = all_neighbors.AllNeighborsParams(
        algo="nn_descent", n_clusters=options["n_clusters"],
        overlap_factor=options["overlap_factor"], metric="euclidean",
        nn_descent_params=nn_descent.IndexParams(metric="euclidean", **native))
    n = len(x)
    kind = cp if mode == "device" else np
    with active(output, "cuvs_all_neighbors"):
        begin = perf_counter()
        resources = MultiGpuResources(device_ids=list(range(provenance["gpu_count"])))
        ids = kind.empty((n, WIDTH), dtype=np.int64)
        distances = kind.empty((n, WIDTH), dtype=np.float32)
        allocated = perf_counter()
        ids, distances = all_neighbors.build(
            x, WIDTH, params, indices=ids, distances=distances,
            resources=resources)
        resources.sync()
        for index in range(provenance["gpu_count"]):
            with cp.cuda.Device(index):
                cp.cuda.runtime.deviceSynchronize()
        finished = perf_counter()
    if mode == "device":
        ids, distances = cp.asarray(ids), cp.asarray(distances)
    if (ids.shape != (n, WIDTH) or distances.shape != (n, WIDTH)
            or ids.dtype != np.int64 or distances.dtype != np.float32):
        raise ValueError("Unexpected cuVS graph shape or dtype")
    export_start = perf_counter()
    files, normalization = graph_export(
        cp, ids, distances, n, work, output, queries, mode == "device")
    save_seconds = perf_counter() - export_start
    graph = dict(
        rows=n, k=K, width=WIDTH, metric="euclidean", self_position=0,
        index_base=0, audited_rows=n, input_sha256=input_hash, files=files,
        gpu_count=provenance["gpu_count"], output_memory=mode,
        source_versions=provenance["versions"],
        controls=options, self_normalization=normalization,
    )
    write_json(manifest, graph)
    return dict(
        actual_backend="cuda_cuvs_all_neighbors_nn_descent",
        fit_seconds=finished - begin, allocation_seconds=allocated - begin,
        graph_build_seconds=finished - allocated, export_and_audit_seconds=save_seconds,
        graph=graph,
        timing_scope="cuVS resource/output allocation through synchronized graph build",
    )


def read_graph(work, n, input_hash, versions, *, materialize=True):
    graph = json.loads((work / "nvidia.knn.json").read_text())
    if (graph["rows"], graph["k"], graph["width"], graph["input_sha256"],
            graph["audited_rows"], graph["metric"], graph["self_position"],
            graph["index_base"], graph["source_versions"]) != (
            n, K, WIDTH, input_hash, n, "euclidean", 0, 0, versions):
        raise ValueError("KNN graph does not match this stage input and runtime")
    paths = graph_paths(work)
    for path in paths:
        record = graph["files"][path.name]
        check_identity(path, record["identity"], record["sha256"])
    if materialize:
        return tuple(resident(path, n, WIDTH, dtype)
                     for path, dtype in zip(paths, ("<i8", "<f4")))
    return graph


def check_fuzzy_graph(graph, n):
    # Some cuML releases infer the host COO extent from its final endpoint IDs.
    graph = graph.tocoo(copy=False)
    if (len(graph.shape) != 2 or any(size > n or size < 1 for size in graph.shape)
            or not 0 < graph.nnz <= 2 * n * WIDTH):
        raise ValueError("Invalid public UMAP fuzzy graph shape")
    for first, last in stages(graph.nnz):
        weights = graph.data[first:last]
        if (not np.all(np.isfinite(weights)) or np.min(weights) < 0
                or np.max(weights) > 1 + 1e-6 or np.any(graph.row[first:last] < 0)
                or np.any(graph.col[first:last] < 0)
                or np.any(graph.row[first:last] >= n) or np.any(graph.col[first:last] >= n)):
            raise ValueError("Invalid fuzzy graph edge or weight")
    return dict(rows=n, observed_coo_shape=list(graph.shape),
                directed_edges=int(graph.nnz), finite_weights=True)


def write_layout(cp, layout, n, output):
    if layout.shape != (n, 2) or layout.dtype != np.float32:
        raise ValueError("Expected n x 2 float32 CUDA layout")
    destination = output / "layout.f32"
    digest = hashlib.sha256()
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    with tempfile.TemporaryDirectory(prefix=".layout-", dir=output) as temp:
        temp_file = Path(temp) / "layout.f32"
        with temp_file.open("xb") as stream:
            for first, last in stages(n):
                block = np.asarray(layout[first:last]) if isinstance(layout, np.ndarray) else (
                    cp.asnumpy(layout[first:last]))
                if not np.isfinite(block).all():
                    raise ValueError(f"Nonfinite coordinates near row {first + 1}")
                lo, hi = np.minimum(lo, block.min(0)), np.maximum(hi, block.max(0))
                chunk = np.ascontiguousarray(block, dtype="<f4").tobytes()
                stream.write(chunk)
                digest.update(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        if not np.all(hi > lo) or temp_file.stat().st_size != n * 8:
            raise ValueError("Incomplete or collapsed coordinate output")
        os.link(temp_file, destination)
    return dict(layout_path=str(destination), layout_sha256=digest.hexdigest(),
                coordinate_bytes=n * 8, finite_rows=n,
                coordinate_min=lo.tolist(), coordinate_max=hi.tolist())


def fit_umap(cp, x, work, output, input_hash, init_path, init_hash, init_identity,
             epochs, versions):
    from cuml.manifold import UMAP

    n = len(x)
    start = perf_counter()
    knn = read_graph(work, n, input_hash, versions)
    graph_load = perf_counter() - start
    check_identity(init_path, init_identity, init_hash)
    start = perf_counter()
    init = resident(init_path, n, 2, "<f4")
    for first, last in stages(n):
        if not np.isfinite(init[first:last]).all():
            raise ValueError("Nonfinite shared initializer")
    model = UMAP(**UMAP_CONTROLS, n_epochs=epochs, init=init, output_type="cupy")
    init_load = perf_counter() - start
    with active(output, "cuml_precomputed_knn_umap"):
        begin = perf_counter()
        layout = model.fit_transform(x, knn_graph=knn)
        cp.cuda.runtime.deviceSynchronize()
        seconds = perf_counter() - begin
    audit_start = perf_counter()
    graph = check_fuzzy_graph(model.graph_, n)
    layout_receipt = write_layout(cp, layout, n, output)
    source_graph = read_graph(work, n, input_hash, versions, materialize=False)
    check_identity(init_path, init_identity, init_hash)
    return dict(
        actual_backend="cuda_cuml_umap_precomputed_knn", fit_seconds=seconds,
        graph_materialization_seconds=graph_load, initializer_load_seconds=init_load,
        graph_build_gpu_count=source_graph["gpu_count"], fit_gpu_count=1,
        export_and_audit_seconds=perf_counter() - audit_start,
        epochs=epochs, init_sha256=init_hash, controls=UMAP_CONTROLS,
        initialization=dict(method="supplied_float32", rescaled=False),
        graph=graph, **layout_receipt,
        timing_scope="Public cuML fit_transform with precomputed KNN and supplied initialization",
    )


def fit_tsne(cp, x, work, output, input_hash, epochs, versions):
    from cuml.manifold import TSNE

    n = len(x)
    if n * WIDTH > np.iinfo(np.int32).max:
        raise ValueError("cuML's dense t-SNE neighbor validator exceeds its signed 32-bit count")
    early, normal = (250, 500) if epochs == 200 else (5, 5)
    # Fixed learning keeps all 30 nonself neighbors plus the required self column.
    controls = dict(n_components=2, perplexity=30, n_neighbors=WIDTH,
                    method="fft", max_iter=early + normal, exaggeration_iter=early,
                    early_exaggeration=12.0, random_state=42, init="random",
                    metric="euclidean", square_distances=True, min_grad_norm=0,
                    learning_rate_method="none", learning_rate=n / 12,
                    output_type="cupy")
    # cuML and RAFT arrays with overlapping lifetimes during dense symmetrization.
    # Sort and FFT workspace depend on the build and remain additional.
    planned_bytes = n * (4 * FEATURES + 56 * WIDTH + 24)
    start = perf_counter()
    knn = read_graph(work, n, input_hash, versions)
    graph_load = perf_counter() - start
    model = TSNE(**controls)
    with active(output, "cuml_precomputed_knn_fft_tsne"):
        begin = perf_counter()
        layout = model.fit_transform(x, knn_graph=knn)
        cp.cuda.runtime.deviceSynchronize()
        seconds = perf_counter() - begin
    audit_start = perf_counter()
    observed_iteration = int(model.n_iter_)
    if observed_iteration not in (early + normal - 1, early + normal):
        raise ValueError(f"cuML FFT t-SNE stopped at iteration {observed_iteration}")
    source_graph = read_graph(work, n, input_hash, versions, materialize=False)
    layout_receipt = write_layout(cp, layout, n, output)
    return dict(
        actual_backend="cuda_cuml_tsne_fft_precomputed_knn", fit_seconds=seconds,
        graph_materialization_seconds=graph_load,
        export_and_audit_seconds=perf_counter() - audit_start,
        graph_build_gpu_count=source_graph["gpu_count"], fit_gpu_count=1,
        controls=controls, early_exaggeration_iter=early, normal_iterations=normal,
        reported_iteration=observed_iteration, planned_symmetrization_bytes=planned_bytes,
        initialization=dict(method="cuml_seeded_random", seed=42),
        timing_scope="Public cuML FFT t-SNE fit_transform with precomputed resident KNN",
        **layout_receipt,
    )


def gpu_pca_frame(block):
    import cudf

    return cudf.DataFrame(block)


def pca_host_scores(frame, expected_rows):
    if frame.shape != (expected_rows, 2):
        raise ValueError("Unexpected shape for a distributed PCA score partition")
    return frame.to_cupy().get()


def pca_worker_device(cpu_ids):
    import cupy as cp

    # Dask-CUDA's topology plugin can set a wider CPU mask than the benchmark.
    for thread in Path("/proc/self/task").iterdir():
        try:
            os.sched_setaffinity(int(thread.name), cpu_ids)
        except ProcessLookupError:
            pass  # The thread finished before its mask could be checked.
    cp.cuda.runtime.deviceSynchronize()
    return dict(pci_bus_id=cp.cuda.Device().pci_bus_id,
                cpu_affinity=sorted(os.sched_getaffinity(0)))


def distributed_pca(x, gpu_count, output, controls):
    import dask.dataframe as dd
    import dask_cuda
    import dask_cudf
    from cuml.dask.decomposition import PCA
    from dask.distributed import Client, wait

    start = perf_counter()
    cpu_ids = sorted(os.sched_getaffinity(0))
    with dask_cuda.LocalCUDACluster(n_workers=gpu_count, threads_per_worker=1,
                                    device_memory_limit=0, memory_limit=0,
                                    dashboard_address=None) as cluster, Client(cluster) as client:
        client.wait_for_workers(gpu_count, timeout=60)
        assigned = client.run(pca_worker_device, cpu_ids)
        if (len(assigned) != gpu_count
                or len({w["pci_bus_id"] for w in assigned.values()}) != gpu_count
                or any(w["cpu_affinity"] != cpu_ids for w in assigned.values())):
            raise ValueError("Dask PCA workers did not match the planned GPU and CPU masks")
        workers = sorted(assigned)
        counts, input_parts = [], []
        part_rows = min(1_000_000, (len(x) + gpu_count - 1) // gpu_count)
        for part, first in enumerate(range(0, len(x), part_rows)):
            block = x[first:first + part_rows]
            target = [workers[part % gpu_count]]
            host_part = client.scatter(block, workers=target, direct=True, hash=False)
            gpu_part = client.submit(gpu_pca_frame, host_part, workers=target, pure=False)
            input_parts.append(gpu_part)
            counts.append(len(block))
        wait(input_parts)
        # Convert a persisted sequence of GPU frames to the public Dask-cuDF input type.
        meta = gpu_pca_frame(np.empty((0, FEATURES), dtype=np.float32))
        device_x = dd.from_delayed(input_parts, meta=meta)
        if not isinstance(device_x._meta, type(meta)) or device_x.npartitions != len(counts):
            raise ValueError("Dask PCA input failed the cuDF partition contract")
        distribution_seconds = perf_counter() - start
        model = PCA(client=client, **controls)
        with active(output, "cuml_dask_pca"):
            begin = perf_counter()
            projected = client.compute(model.fit_transform(device_x).to_delayed())
            wait(projected)
            if len(projected) != len(counts) or any(p.status != "finished" for p in projected):
                raise RuntimeError("Dask PCA projection failed or changed its partition count")
            if client.run(pca_worker_device, cpu_ids) != assigned:
                raise ValueError("Dask PCA workers changed during fit")
            seconds = perf_counter() - begin
        collect_start = perf_counter()
        scores = np.concatenate(client.gather([
            client.submit(pca_host_scores, part, count, pure=False)
            for part, count in zip(projected, counts)
        ]))
        info = dict(fit_gpu_count=gpu_count, device_assignments=assigned,
                    partitions=len(counts), input_distribution_seconds=distribution_seconds,
                    output_collection_seconds=perf_counter() - collect_start,
                    dask_cudf_version=dask_cudf.__version__)
        return scores, model.components_, model.mean_, seconds, info


def fit_pca(cp, x, output, queries, gpu_count):
    controls = dict(n_components=2, whiten=False, svd_solver="full")
    if gpu_count == 1:
        from cuml.decomposition import PCA

        model = PCA(**controls, output_type="cupy")
        with active(output, "cuml_pca"):
            begin = perf_counter()
            layout = model.fit_transform(x)
            cp.cuda.runtime.deviceSynchronize()
            seconds = perf_counter() - begin
        components, mean = model.components_, model.mean_
        info = dict(fit_gpu_count=1)
        engine = "cuda_cuml_pca"
    else:
        layout, components, mean, seconds, info = distributed_pca(
            x, gpu_count, output, controls)
        engine = "cuda_cuml_dask_pca"
    audit_start = perf_counter()
    if hasattr(components, "to_cupy"):
        components = components.to_cupy()
    if hasattr(mean, "to_cupy"):
        mean = mean.to_cupy()
    components, mean = cp.asnumpy(components), cp.asnumpy(mean)
    if (components.shape != (2, FEATURES) or mean.shape != (FEATURES,)
            or not np.isfinite(components).all() or not np.isfinite(mean).all()
            or not np.allclose(components @ components.T, np.eye(2), atol=1e-5)):
        raise ValueError("Invalid PCA center or loadings")
    rows = np.asarray(queries) - 1
    expected = (x[rows].astype(np.float64) - mean) @ components.T
    observed = cp.asnumpy(layout[rows])
    score_error = float(np.max(np.abs(expected - observed)) / max(1, np.max(np.abs(expected))))
    if not np.isfinite(score_error) or score_error > 1e-4:
        raise ValueError(f"PCA score verification failed: scaled residual {score_error}")
    layout_receipt = write_layout(cp, layout, len(x), output)
    return dict(info, actual_backend=engine, fit_seconds=seconds, settings=controls,
                score_relative_error=score_error,
                export_and_audit_seconds=perf_counter() - audit_start,
                timing_scope="Public cuML fit and synchronized rank-two projection",
                **layout_receipt)


def execute(path):
    plan, stage, n, work, output, queries, version, init = load_plan(path)
    began = iso_time()
    info = dict(stage=stage, method=stage, rows=n, started_utc=began, storage="resident",
                n_features=FEATURES, k=K, epochs=plan["epochs"],
                input_sha256=plan.get("input_sha256"), plan_sha256=sha256(path),
                worker_sha256=sha256(Path(__file__).resolve()),
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                omp_threads=os.environ.get("OMP_NUM_THREADS"))
    try:
        cp, provenance = runtime(stage, version, plan.get("gpu_count", 2 if stage == "knn" else 1))
        info.update(provenance)
        data = Path(plan["input"]) if plan.get("input") else work / "input.f32"
        check_identity(data, plan.get("input_identity"), plan["input_sha256"])
        start = perf_counter()
        x = resident(data, n, FEATURES, "<f4")
        info["input_materialization_seconds"] = perf_counter() - start
        if stage == "knn":
            mode = plan.get("knn_output_memory", "host")
            if mode not in ("device", "host"):
                raise ValueError("knn_output_memory must be device or host")
            if mode == "host" and numeric_version(provenance["versions"]["cuvs"]) < (26, 12, 0):
                raise ValueError("This cuVS runtime requires device KNN outputs")
            options = knn_controls(plan, n)
            info.update(knn_controls=options, knn_output_memory=mode)
            result = build_graph(cp, x, work, output, queries, plan["input_sha256"],
                                 provenance, mode, options)
        elif stage == "pca":
            result = fit_pca(cp, x, output, queries, provenance["gpu_count"])
        elif stage == "tsne":
            result = fit_tsne(cp, x, work, output, plan["input_sha256"], plan["epochs"],
                              provenance["versions"])
        else:
            result = fit_umap(cp, x, work, output, plan["input_sha256"],
                              init, plan["init_sha256"], plan.get("init_identity"), plan["epochs"],
                              provenance["versions"])
        check_identity(data, plan.get("input_identity"), plan["input_sha256"])
    except (Exception, KeyboardInterrupt) as error:
        write_json(output / "result.json", dict(
            info, status="failed", completed_utc=iso_time(),
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            error_type=type(error).__name__, error=str(error)[:1000]))
        raise
    write_json(output / "result.json", dict(
        info, **result, status="pass", completed_utc=iso_time(),
        input_sha256=plan["input_sha256"],
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    if sys.byteorder != "little" or not sys.platform.startswith("linux"):
        parser.error("This CUDA worker requires little-endian Linux")
    execute(parser.parse_args().plan.resolve(strict=True))


if __name__ == "__main__":
    main()
