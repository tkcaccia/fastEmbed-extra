"""Resident one-GPU RAPIDS comparator for Figure 6.

After inputs.py prepare, run python -Bu rapids.py WORK RECORDS under the
shared monitor with one visible RTX PRO 6000 Blackwell and eight bound cores.
Only the one KNN build is timed as KNN. The two fits each consume its host
tuple and return a host layout. Host/device conversions, initialization and
synchronization are inside their clocks. File export and audits are outside.
"""
import argparse
import csv
import gc
import hashlib
import importlib.util
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

# The launcher uses isolated Python. Load exactly the adjacent audited helper.
_spec = importlib.util.spec_from_file_location("inputs", Path(__file__).with_name("inputs.py"))
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)
require = audit.require

K = 30
WIDTH = K + 1  # cuML requires the row itself first.
VERSIONS = {"cuml": "26.12.00", "cuvs": "26.12.00", "cupy": "14.2.0"}
BUILD = dict(graph_degree=64, intermediate_graph_degree=128,
             max_iterations=20, termination_threshold=0.0001)
CLUSTERS = dict(n_clusters=32, overlap_factor=4)


def runtime():
    import cupy as cp
    import cuvs
    import cuml
    from cuvs.common import MultiGpuResources
    from cuvs.neighbors import all_neighbors, nn_descent
    from cuml.manifold import TSNE, UMAP

    versions = dict(cuml=cuml.__version__, cuvs=cuvs.__version__, cupy=cp.__version__)
    require(versions == VERSIONS, f"Unexpected RAPIDS runtime {versions}")
    cuda = cp.cuda.runtime
    require(cuda.getDeviceCount() == 1, "Require one visible GPU")
    props = cuda.getDeviceProperties(0)
    name = props["name"]
    name = name.decode() if isinstance(name, bytes) else name
    require("RTX PRO 6000" in name.upper() and "BLACKWELL" in name.upper(), name)
    cpus = sorted(os.sched_getaffinity(0))
    cores = {(Path("/sys/devices/system/cpu") / f"cpu{i}" / "topology" /
                "thread_siblings_list").read_text().strip() for i in cpus}
    require(len(cores) == len(cpus) == 8 and os.getenv("OMP_NUM_THREADS") == "8",
            "Require eight bound physical CPU cores and OMP_NUM_THREADS=8")
    execution = dict(versions=versions, device=name, gpu_count=1, cpu_affinity=cpus,
                     device_bytes=int(props["totalGlobalMem"]), storage="resident",
                     cuda_driver=cuda.driverGetVersion(), cuda_runtime=cuda.runtimeGetVersion(),
                     rows=audit.N, features=audit.D, k=K, seed=42,
                     input_sha256=audit.PREFIX, initialization="package-native")
    return SimpleNamespace(resources=MultiGpuResources, all_neighbors=all_neighbors,
                           nn_descent=nn_descent, tsne=TSNE, umap=UMAP,
                           synchronize=cuda.deviceSynchronize, execution=execution)


def public_knn(api, x):
    """Use the published cuVS all-neighbors controls, including host outputs."""
    params = api.all_neighbors.AllNeighborsParams(
        algo="nn_descent", metric="euclidean", **CLUSTERS,
        nn_descent_params=api.nn_descent.IndexParams(metric="euclidean", **BUILD))
    resources = api.resources(device_ids=[0])
    ids = np.empty((len(x), WIDTH), dtype=np.int64)
    distances = np.empty_like(ids, dtype=np.float32)
    graph = api.all_neighbors.build(x, WIDTH, params, indices=ids,
                                    distances=distances, resources=resources)
    resources.sync()
    api.synchronize()
    return tuple(graph)


def normalize(graph, n, block=65536):
    """Handle self ties in place, keeping one 31-column resident graph."""
    ids, dist = graph
    require(all(isinstance(a, np.ndarray) and a.flags.c_contiguous and
                a.shape == (n, WIDTH) for a in graph) and
            ids.dtype == np.int64 and dist.dtype == np.float32, "Invalid cuVS tuple")
    moved = inserted = 0
    for first in range(0, n, block):
        i, d = ids[first:first+block], dist[first:first+block]
        rows = np.arange(first, first+len(i))
        require((i >= 0).all() and (i < n).all() and np.isfinite(d).all()
                and (d >= 0).all() and (d[:, 1:]+1e-6 >= d[:, :-1]).all()
                and (np.diff(np.sort(i, axis=1), axis=1) > 0).all(),
                f"Invalid neighbors near row {first+1}")
        fix = (i[:, 0] != rows) | (d[:, 0] != 0)
        if not fix.any():
            continue
        match = i[fix] == rows[fix, None]
        present = match.any(axis=1)
        moved += int(present.sum())
        inserted += int((~present).sum())
        drop = np.where(present, match.argmax(axis=1), K)
        cols = np.arange(K)[None, :]
        keep = cols + (cols >= drop[:, None])
        for a in (i, d):
            a[fix, 1:] = np.take_along_axis(a[fix], keep, axis=1)
        i[fix, 0], d[fix, 0] = rows[fix], 0
    return dict(rows=n, self_repositioned=moved, self_inserted=inserted,
                bytes=sum(a.nbytes for a in graph), index_base=0, self_position=0)


def fingerprint(graph):
    return [hashlib.sha256(memoryview(a).cast("B")).hexdigest() for a in graph]


def parameters(method, n):
    common = dict(n_neighbors=WIDTH, n_components=2, metric="euclidean",
                  random_state=42, output_type="numpy")
    if method == "umap":
        # Keep cuML's spectral policy, including its default epoch kernel.
        return dict(**common, init="spectral", n_epochs=200)
    require(method == "tsne", "Unsupported method")
    # Fix the schedule and KNN width to the historical protocol. Adaptive
    # learning in this release can otherwise change the requested width.
    return dict(**common, init="pca", method="fft", perplexity=30,
                max_iter=750, exaggeration_iter=250, early_exaggeration=12.0,
                learning_rate_method="none", learning_rate=n/12,
                min_grad_norm=0, square_distances=True)


def public_embedding(api, method, x, graph, params):
    model = getattr(api, method)(**params)
    y = model.fit_transform(x, knn_graph=graph)
    api.synchronize()
    return model, y


def audit_graph(work, records, ref, graph, n):
    ids = graph[0]
    path = work/"predicted.csv"
    with path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "rank", "neighbor"])
        for q in sorted(ref):
            writer.writerows((q, j, int(v)+1) for j, v in enumerate(ids[q-1, 1:], 1))
    result = audit.recall(ref, audit.neighbor_rows(path, n=n), n=n)
    result.update(reference_sha256=audit.EXACT, audit_ids_sha256=audit.QUERY_IDS,
                  candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  input_sha256=audit.PREFIX)
    audit.save(records/"recall.json", result)
    return result


def audit_layout(method, model, layout, x, rows, work, records, reference):
    n = len(x)
    require(isinstance(layout, np.ndarray) and layout.shape == (n, 2)
            and layout.dtype == np.float32, "Expected float32 host coordinates")
    require(model.n_neighbors == WIDTH and model.init == ("pca" if method == "tsne" else "spectral"),
            "Unexpected cuML neighbor count or initialization")
    if method == "tsne":
        count = int(model.n_iter_)
        require(count in (749, 750), f"Unexpected t-SNE final iteration {count}")
        detail = dict(reported_iteration=count)
    else:
        require(model.n_epochs == 200, "UMAP schedule changed")
        detail = dict(requested_epochs=200, observed_epochs=None,
                      scope="Public fit returned, no per-epoch callback")
    path = work/(method+".f32")
    with path.open("xb") as out:
        for first in range(0, n, audit.BLOCK):
            np.ascontiguousarray(layout[first:first+audit.BLOCK], dtype="<f4").tofile(out)
    panel, result = audit.scored_coordinates(path, n, rows, reference)
    features = x[np.asarray(rows)-1]
    metrics = audit.quality(features, panel)
    result.update(method=method, initialization="package-native", evaluated_rows=len(rows),
                  input_sha256=audit.PREFIX, evaluation_ids_sha256=audit.EVAL_IDS,
                  evaluation_features_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
                  evaluation_layout_sha256=hashlib.sha256(panel.tobytes()).hexdigest(),
                  metrics=metrics, k=K, trustworthiness=metrics["30"]["trustworthiness"],
                  continuity=metrics["30"]["continuity"], preserve_at_30=metrics["30"]["preservation"],
                  scope="exact_within_common_evaluation_rows", ties="ascending one-based input ID")
    audit.save(records/(method+"-quality.json"), result)
    return detail


def timed(name, function, receipt):
    gc.collect()
    print("BEGIN", name, time.time(), flush=True)
    start = time.perf_counter()
    try:
        value = function()
    finally:
        receipt["attempt_seconds"] = time.perf_counter()-start
        print("END", name, time.time(), flush=True)
    return value


def failed(receipt, exc):
    receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    print("FAILED", receipt["method"], repr(exc), flush=True)


def run(api, x, work, records, rows, reference):
    dest = records/"fit"
    require(not any((work/name).exists() for name in ("predicted.csv", "tsne.f32", "umap.f32")),
            "Refuse to overwrite existing results")
    stages = {}
    r = dict(method="knn", implementation="cuVS all_neighbors", gpu_count=1,
             controls=dict(algo="nn_descent", metric="euclidean", width=WIDTH, **BUILD, **CLUSTERS),
             timing_scope="Public build with host output and synchronization")
    graph = hashes = None
    try:
        graph = timed("knn", lambda: public_knn(api, x), r)
        start = time.perf_counter()
        metadata = normalize(graph, len(x))
        r["normalization_and_validation_seconds"] = time.perf_counter()-start
        hashes = fingerprint(graph)
        scores = audit_graph(work, records, reference, graph, len(x))
        audit.save(dest/"knn-audit.json", dict(**metadata, graph_sha256=hashes, **scores))
        require(scores["passed"], "KNN mean and held-out recall must exceed 0.99")
        r.update(status="pass", seconds=r["attempt_seconds"])
    except Exception as exc:
        failed(r, exc)
    audit.save(dest/"knn.json", r)
    stages["knn"] = r["status"]
    for method in ("umap", "tsne"):
        params = parameters(method, len(x))
        r = dict(method=method, implementation="cuML", gpu_count=1, controls=params,
                 initialization="package-native", knn_included=False,
                 timing_scope="Public constructor and fit_transform through host return and synchronization")
        if stages["knn"] != "pass" or (method == "tsne" and fingerprint(graph) != hashes):
            r.update(status="skipped", reason="No unchanged, audited KNN")
        else:
            try:
                r.update(graph_sha256=hashes, host_input_bytes=x.nbytes,
                         host_graph_bytes=sum(a.nbytes for a in graph),
                         physical_transfer_bytes=None)
                model, y = timed(method, lambda: public_embedding(api, method, x, graph, params), r)
                detail = audit_layout(method, model, y, x, rows, work, records, reference)
                r.update(status="pass", seconds=r["attempt_seconds"], host_output_bytes=y.nbytes, **detail)
            except Exception as exc:
                failed(r, exc)
            finally:
                model = y = None
        audit.save(dest/(method+".json"), r)
        stages[method] = r["status"]
    ok = all(s == "pass" for s in stages.values())
    audit.save(dest/"complete.json", dict(passed=ok, stages=stages))
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("records", type=Path)
    a = parser.parse_args()
    meta, reference = audit.historical(audit.asset("input-receipt.json"), audit.asset("exact-50m.csv"))
    audit.verify(a.work, a.records, meta, reference)
    dest = a.records/"fit"
    dest.mkdir()
    api = runtime()
    audit.save(dest/"execution.json", api.execution)
    start = time.perf_counter()
    x = np.fromfile(a.work/"input.f32", dtype="<f4").reshape(audit.N, audit.D)
    audit.save(dest/"input-load.json", dict(seconds=time.perf_counter()-start))
    require(hashlib.sha256(memoryview(x).cast("B")).hexdigest() == audit.PREFIX,
            "Resident feature checksum mismatch")
    ok = run(api, x, a.work, a.records, meta["evaluation_rows"], reference)
    if not ok:
        raise SystemExit("One or more RAPIDS stages failed or were skipped")


if __name__ == "__main__":
    main()
