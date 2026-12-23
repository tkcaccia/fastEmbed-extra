"""Matched-graph diagnostic. This fixture measures quality, not GPU scaling."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist


def require(test, why):
    if not test:
        raise ValueError(why)


def digest(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def store(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def matrix(path, dtype, n, width):
    require(path.stat().st_size == n * width * 4, f"Incorrect length: {path}")
    return np.fromfile(path, dtype=dtype).reshape(n, width)


def layout(path, n):
    y = matrix(path, "<f4", n, 2)
    require(np.isfinite(y).all() and (np.ptp(y, axis=0) > 0).all(), "Invalid coordinates")
    return y


def ranks(matrix):
    distances = cdist(matrix, matrix, metric="sqeuclidean")
    np.fill_diagonal(distances, np.inf)
    order = distances.argsort(axis=1, kind="stable")
    rank = np.empty(order.shape, dtype=np.int32)
    rank[np.arange(len(order))[:, None], order] = np.arange(1, len(order) + 1)
    return rank, order


def score(reference, coords):
    rank_x, near_x = reference
    rank_y, near_y = ranks(coords)
    m = len(coords)
    rows = np.arange(m)[:, None]
    scores = {}
    for k in (10, 30, 100):
        xr = rank_x[rows, near_y[:, :k]]
        yr = rank_y[rows, near_x[:, :k]]
        norm = 2 / (m * k * (2 * m - 3 * k - 1))
        scores[k] = dict(trustworthiness=1.0 - norm * np.maximum(0, xr - k).sum(),
                         continuity=1.0 - norm * np.maximum(0, yr - k).sum(),
                         preservation=float((xr <= k).mean()))
    return scores


def measure(x, files, n):
    ix = np.sort(np.random.default_rng(4771).choice(n, 2000, replace=False))
    ref = ranks(x[ix])
    result = {}
    for name, path in files.items():
        y = layout(path, n)
        result[name] = dict(sha256=digest(y), finite_rows=n, minimum=y.min(0).tolist(),
                            maximum=y.max(0).tolist(), metrics=score(ref, y[ix]))
    return dict(rows=n, evaluation="within 2000 fixed sample rows, ties by input row",
                seed=4771, zero_based_rows_sha256=digest(ix.astype("<i8")), layouts=result)


def read_source(file, n):
    with file.open("rb") as f:
        rows, d = np.fromfile(f, "<i4", 2)
        require(rows >= n and d == 96, "Expected a 96-column Deep1B prefix")
        x = np.fromfile(f, "<f4", n*96).reshape(n, 96)
    require(np.isfinite(x).all(), "Nonfinite input")
    return x


def historical(x, n, out, evidence):
    records = {arm: json.loads((evidence/arm/"receipt.json").read_text())
               for arm in ("fastEmbedR", "cuML")}
    a, b = records.values()
    require(a["effective_controls"] == b["effective_controls"]
            and a["loaded_payloads"] == b["loaded_payloads"]
            and a["loaded_payloads"]["features"]["sha256"] == digest(x),
            "Mismatched inputs")
    for arm, receipt in records.items():
        require(receipt["status"] == "verified" and receipt["completed_epochs"] == 200
                and receipt["layout"]["sha256"] == digest(layout(evidence/arm/"layout.f32", n)),
                f"Unverified {arm}")
    summary = measure(x, {a: evidence/a/"layout.f32" for a in records}, n)
    summary.update(scope="prior matched control, not the candidate build",
                   inputs=a["loaded_payloads"], controls=a["effective_controls"])
    store(out/"historical.json", summary)


def main():
    mode, file, n, path = sys.argv[1:5]
    n, out = int(n), Path(path)
    require(2000 <= n <= 1_000_000, "Diagnostic range is 2,000 to 1,000,000 rows")
    x = read_source(Path(file), n)
    if mode == "historical":
        return historical(x, n, out, Path(sys.argv[5]))
    if mode == "start":
        y = np.random.default_rng(42).random((n, 2), dtype=np.float32)
        y *= 20
        y -= 10
        with (out/"scratch"/"init.f32").open("xb") as f:
            y.tofile(f)
        store(out/"receipts"/"source.json", dict(rows=n, features_sha256=digest(x), init_sha256=digest(y)))
        return
    seal = json.loads((out/"receipts"/"source.json").read_text())
    init = layout(out/"scratch"/"init.f32", n)
    require(seal == dict(rows=n, features_sha256=digest(x), init_sha256=digest(init)),
            "Input or initializer changed")
    run(mode, x, init, n, out)


def same_neighbors(x, block, n):
    ids = matrix(block.with_suffix(".ids"), "<i4", n, 30)
    dist = matrix(block.with_suffix(".dist"), "<f4", n, 30)
    require(np.isfinite(dist).all() and dist.min() >= 0 and np.all(np.diff(dist, axis=1) >= -1e-6),
            "Invalid KNN distances")
    require(ids.min() >= 0 and ids.max() < n and np.all(ids != np.arange(n)[:, None]) and
            np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0), "Invalid nonself rank-30 KNN")
    rows = np.random.default_rng(1717).choice(n, 128, replace=False)
    error = np.linalg.norm(x[rows, None, :].astype(float) - x[ids[rows]], axis=2) - dist[rows]
    require(np.max(abs(error)) < 0.002, "Check Euclidean vs squared distances")
    # cuML consumes a physical self column before the same 30 logical neighbors.
    i64 = np.empty((n, 31), dtype="<i8")
    f32 = np.empty((n, 31), dtype="<f4")
    i64[:, 0], f32[:, 0] = np.arange(n), 0
    i64[:, 1:], f32[:, 1:] = ids, dist
    audit = dict(id_sha256=digest(ids), distance_sha256=digest(dist),
                 self_column=0, physical_width=31, logical_width=30,
                 max_distance_error_on_128_rows=float(np.max(abs(error))))
    require(np.array_equal(i64[:, 1:], ids) and digest(f32[:, 1:]) == digest(dist),
            "Adapter changed KNN")
    return i64, f32, audit


def check(csr, n):
    require(csr.shape == (n, n) and 0 < csr.nnz <= 60*n,
            "Invalid fuzzy graph dimensions")
    csr.check_format(full_check=True)
    require(np.isfinite(csr.data).all() and csr.data.min() >= 0 and csr.data.max() <= 1.00001,
            "Invalid fuzzy weights")
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    require(csr.nnz > 0 and not np.any(csr.diagonal()) and csr.data.max() <= 1.00001,
            "Self-loops, collapsed graph or invalid duplicate edge")
    return csr


def import_csr(prefix, n):
    ptr = matrix(prefix.with_suffix(".ptr"), "<i4", n+1, 1).ravel()
    m = int(ptr[-1])
    require(0 < m <= n*60 and ptr[0] == 0 and np.all(np.diff(ptr) >= 0), "Invalid offsets")
    ids = matrix(prefix.with_suffix(".id"), "<i4", m, 1).ravel()
    w = matrix(prefix.with_suffix(".wt"), "<f4", m, 1).ravel()
    return check(sparse.csr_matrix((w, ids, ptr), shape=(n, n)), n)


def describe(csr):
    return dict(edges=int(csr.nnz), weight_sum=float(csr.data.sum(dtype=np.float64)),
                eligible_at_200=int((csr.data >= csr.data.max() / 200).sum()),
                ptr_sha256=digest(csr.indptr.astype("<i4", copy=False)),
                id_sha256=digest(csr.indices.astype("<i4", copy=False)),
                wt_sha256=digest(csr.data.astype("<f4", copy=False)))


def compare(a, b):
    # CSR subtraction skips exactly equal edges. The intersection includes them.
    common = a.sign().multiply(b.sign()).nnz
    require(common > 0, "Disjoint fuzzy graphs")
    diff = (a - b).multiply(a.sign()).multiply(b.sign())
    diff.eliminate_zeros()
    return dict(shared=int(common), native_only=int(a.nnz-common), cuml_only=int(b.nnz-common),
                differing_shared=int(diff.nnz), shared_mean_abs=float(abs(diff.data).sum(dtype=float)/common),
                shared_max_abs=float(abs(diff.data).max(initial=0)))


def membership_signature(ids, dist, graphs):
    # On edges without a reciprocal KNN entry, the fuzzy union is just the
    # expressed directional membership. Exclude duplicate-distance corner cases.
    n = len(ids)
    sample = np.random.default_rng(9919).choice(n, min(1024, n), replace=False)
    sample = sample[dist[sample, 1] > 0]
    nbr = ids[sample, 1:]
    d = dist[sample, 1:].astype(float)
    gaps = d - d[:, :1]
    use = (gaps > 0) & (~np.any(ids[nbr, 1:] == sample[:, None, None], axis=2))
    use &= ((gaps == 0).sum(axis=1) <= 4)[:, None]
    row, col = np.nonzero(use)
    if not len(row):
        return dict(sampled_rows=int(len(sample)), one_way_shared_edges=0)
    values = {key: np.asarray(g[sample[row], nbr[row, col]]).ravel()
              for key, g in graphs.items()}
    observed = np.ones(len(row), dtype=bool)
    for w in values.values():
        observed &= w > 0
    result = dict(sampled_rows=int(len(sample)), one_way_shared_edges=int(observed.sum()))
    if not observed.any():
        return result
    for width in (30, 31):
        # Independent high precision bandwidth solve. Both tests have 30
        # distances, only the log2 target changes.
        lo = np.zeros(len(d))
        hi = np.maximum(1.0, d[:, -1] * 100)
        for _ in range(48):
            mid = (lo + hi) / 2
            below = np.exp(-gaps / mid[:, None]).sum(1) < np.log2(width)
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        sigma = np.maximum((lo + hi) / 2, d.sum(1) * 1e-3 / width)
        predicted = np.exp(-gaps[row, col]/sigma[row])
        result[f"log2_{width}_mae"] = {
            key: float(np.mean(abs(w[observed] - predicted[observed])))
            for key, w in values.items()}
    return result


def retained_inputs(model, cp, ids, dist, init):
    state = {}
    for name, expected in (("_knn_indices", ids), ("_knn_dists", dist), ("init", init)):
        item = getattr(model, name, None)
        if item is None:
            state[name] = "not exposed"
            continue
        if hasattr(item, "to_output"):
            item = item.to_output("numpy")
        if isinstance(item, cp.ndarray):
            item = cp.asnumpy(item)
        retained = np.asarray(item)
        require(retained.shape in (expected.shape, (expected.size,)) and
                np.array_equal(retained.reshape(expected.shape), expected),
                f"cuML changed retained {name}")
        state[name] = "verified"
    return state


def cuml_fit(x, init, ids, dist, prefix):
    import cupy as cp
    import cuml
    from cuml.manifold import UMAP
    require(cp.cuda.runtime.getDeviceCount() == 1, "Expose exactly one card")
    controls = dict(n_neighbors=31, n_components=2, n_epochs=200, min_dist=.1, spread=1.,
                    learning_rate=1., negative_sample_rate=5, repulsion_strength=1.,
                    local_connectivity=1., set_op_mix_ratio=1., metric="euclidean",
                    random_state=42, force_serial_epochs=False, output_type="cupy")
    before = [digest(block) for block in (ids, dist, x, init)]
    model = UMAP(init=init.copy(), **controls)
    cp.cuda.runtime.deviceSynchronize()
    started = time.monotonic()
    output = model.fit_transform(x, knn_graph=(ids, dist))
    cp.cuda.runtime.deviceSynchronize()
    elapsed = time.monotonic() - started
    y = cp.asnumpy(output)
    require(y.dtype == np.float32 and y.shape == (len(x), 2), "Incorrect cuML layout")
    y.tofile(prefix.with_suffix(".f32"))
    layout(prefix.with_suffix(".f32"), len(x))
    require(before == [digest(block) for block in (ids, dist, x, init)], "cuML modified input")
    receipt = dict(cuml=cuml.__version__, cupy=cp.__version__, settings=controls,
                   consumed=retained_inputs(model, cp, ids, dist, init),
                   precomputed_call_seconds=elapsed, layout_sha256=digest(y),
                   graph_exported=False)
    try:
        graph = getattr(model, "graph_", None)
    except (AttributeError, NotImplementedError) as err:
        receipt["graph_unavailable"] = type(err).__name__
        return receipt
    if graph is None:
        receipt["graph_unavailable"] = "graph_ not exposed"
        return receipt
    if hasattr(graph, "get"):
        graph = graph.get()
    if not sparse.issparse(graph):
        receipt["graph_unavailable"] = "unsupported public type " + str(type(graph))
        return receipt
    require(graph.dtype == np.float32 and max(graph.shape) <= len(x), "Unexpected cuML graph")
    csr = graph.tocsr(copy=True)
    csr.resize((len(x), len(x)))
    csr = check(csr, len(x))
    for extension, values, dtype in ((".ptr", csr.indptr, "<i4"), (".id", csr.indices, "<i4"),
                                      (".wt", csr.data, "<f4")):
        values.astype(dtype, copy=False).tofile(prefix.with_suffix(extension))
    receipt.update(graph_exported=True, graph=describe(csr))
    return receipt


def run(mode, x, init, n, out):
    directory, data = out/"receipts", out/"scratch"
    native = json.loads((directory/"native.json").read_text())
    require(native["rows"] == n and native["host_test_only"] == (mode == "host"),
            "Unexpected native run")
    arms = list(native["arms"])
    changed = int(native["repair"]["changed_rows"])
    require(arms == (["raw", "repaired"] if changed else ["raw"]), "Missing repair arm")
    if changed:
        ii = [matrix(data/f"{case}.ids", "<i4", n, 30) for case in arms]
        dd = [matrix(data/f"{case}.dist", "<f4", n, 30) for case in arms]
        altered = (ii[0] != ii[1]) | (dd[0] != dd[1])
        require(not altered[:, :29].any() and altered.any(axis=1).sum() == changed,
                "Unexpected repair changes")
        del ii, dd, altered
    if mode in ("host", "cuml"):
        records = {}
        for arm in arms:
            ids, dist, audit = same_neighbors(x, data/arm, n)
            native_graph = import_csr(data/f"{arm}-native", n)
            if mode == "host":
                require(compare(native_graph, native_graph)["differing_shared"] == 0, "CSR parity")
                scores = score(ranks(x[:2000]), x[:2000])
                require(all(v == 1 for d in scores.values() for v in d.values()), "Metric parity")
                records[arm] = dict(host_fixture=True, gpu_test=False,
                    membership=membership_signature(ids, dist, {"native": native_graph}))
            else:
                records[arm] = cuml_fit(x, init, ids, dist, data/f"{arm}-cuml")
                if records[arm]["graph_exported"]:
                    vendor_graph = import_csr(data/f"{arm}-cuml", n)
                    records[arm]["difference"] = compare(native_graph, vendor_graph)
                    records[arm]["membership"] = membership_signature(
                        ids, dist, {"native": native_graph, "cuml": vendor_graph})
                    del vendor_graph
            records[arm].update(knn=audit, native_graph=describe(native_graph))
            del ids, dist, native_graph
        store(directory/f"{mode}.json", dict(arms=records, identical_repair_skipped=(changed == 0)))
        return
    require(mode == "score", "Unknown stage")
    records = json.loads((directory/"cuml.json").read_text())["arms"]
    replay = json.loads((directory/"replay.json").read_text())
    files = {"start": data/"init.f32"}
    for arm in arms:
        record = records[arm]
        for method in ("native", "cuml"):
            files[f"{arm}-{method}"] = data/f"{arm}-{method}.f32"
        if record["graph_exported"]:
            require(replay[arm]["optimizer"] == native["arms"][arm]["fit"]["optimizer"]
                    and describe(import_csr(data/f"{arm}-cuml", n)) == record["graph"],
                    "Changed graph or optimizer")
            files[f"{arm}-replay"] = data/f"{arm}-replay.f32"
    result = measure(x, files, n)
    result["scope"] = "single seed, single card; precomputed neighbors; no scaling or optimizer-only claim"
    store(directory/"quality.json", result)


if __name__ == "__main__":
    main()
