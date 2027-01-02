"""Figure 6 resident input preparation and post-fit audits, outside fit timers.

    python inputs.py prepare SOURCE_FBIN WORK RECORDS
    python inputs.py preflight WORK RECORDS
    python inputs.py recall WORK RECORDS PREDICTED.csv
    python inputs.py score WORK RECORDS {tsne,umap} LAYOUT.f32 [--saved-graph-ids IDS.u32]

Both CSV panels and neighbor IDs are one-based. Raw matrices are row-major
little-endian float32 without an fbin header. The original evaluation panel
is fixed in the historical receipt, independent of the exact KNN queries.
Each embedding computes its own starting coordinates inside its timed fit.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

N, D, K, SOURCE_N, SEED = 50_000_000, 96, 30, 100_000_000, 42
BLOCK = 262144
HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "resident-paired-20261211" / "runner-source" / "shared"
PREFIX = "31f974fbc76702e06cd07fb639f313440313745ff2870d20c54d6d0a13c61890"
RECEIPT = "506b0f59e0c7bf8779ef93c42addfc00dbb70dc8687e2a3ee62f1964e9a14bc7"
EXACT = "9e8877f168375d921d0e35dd931a4d397019c134958933c0e93f927d32fe3c83"
EVAL_IDS = "dc9ddc8b563d8fd52caa5cf83929fd7898464677562060ac8843c2d94a499aa7"
QUERY_IDS = "0f625b703dc0f7bac6f020ddb7c63317921d68a8468b4cf18e4bcfc231a01acd"
INITIALIZATION = "package-native"
FULL_AUDIT = "full-layout-directed-overlap-v1"
STAGED_FILES = ("input.f32", "audit-rows.csv", "evaluation-rows.csv")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, data):
    text = json.dumps(data, allow_nan=False, indent=2) + "\n"
    with path.open("x") as f:
        f.write(text)


def asset(name):
    local = HERE / name
    return local if local.is_file() else SHARED / name


def identity(path):
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def hash_ids(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def neighbor_rows(path, n=N, k=K):
    groups = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f, strict=True)
        require(next(reader, None) == ["row", "rank", "neighbor"], "neighbor CSV header")
        for row in reader:
            require(len(row) == 3 and all(v.isascii() and v.isdecimal() for v in row),
                    "expected integer row, rank and neighbor")
            q, rank, j = map(int, row)
            require(1 <= q <= n and 1 <= j <= n and j != q, "invalid neighbor ID")
            hits = groups.setdefault(q, set())
            require(rank == len(hits)+1 <= k and j not in hits, "duplicate or missing rank")
            hits.add(j)
    require(groups and all(len(v) == k for v in groups.values()), "incomplete neighbor sets")
    return groups


def historical(receipt, exact):
    raw = receipt.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RECEIPT and
            hashlib.sha256(exact.read_bytes()).hexdigest() == EXACT,
            "historical input receipt or exact panel changed")
    meta = json.loads(raw)
    require((meta["rows"], meta["dimensions"], meta["bytes"], meta["prefix_sha256"])
            == (N, D, 4*N*D, PREFIX), "wrong historical input")
    evaluation = meta["evaluation_rows"]
    reference = neighbor_rows(exact)
    queries = sorted(reference)
    require(len(evaluation) == 2000 and evaluation == sorted(set(evaluation)) and
            1 <= evaluation[0] <= evaluation[-1] <= N and hash_ids(evaluation) == EVAL_IDS,
            "historical evaluation IDs changed")
    require(len(queries) == 128 and hash_ids(queries) == QUERY_IDS and
            set(queries).isdisjoint(evaluation), "historical audit IDs changed")
    return meta, reference


def stage_prefix(source, dst, expected, rows=N, columns=D, source_rows=SOURCE_N):
    require(source.stat().st_size == 8+4*columns*source_rows and 0 < rows <= source_rows,
            "incorrect source size")
    digest = hashlib.sha256()
    with source.open("rb") as src, dst.open("xb") as out:
        require(struct.unpack("<II", src.read(8)) == (source_rows, columns), "fbin header")
        left = rows * columns * 4
        while left:
            data = src.read(min(1 << 24, left))
            require(data and np.isfinite(np.frombuffer(data, "<f4")).all(), "short or nonfinite input")
            digest.update(data)
            out.write(data)
            left -= len(data)
    require(digest.hexdigest() == expected and dst.stat().st_size == 4*rows*columns,
            "raw feature prefix SHA-256 mismatch")


def evaluation_features(path, meta):
    n, d = meta["rows"], meta["dimensions"]
    require(path.stat().st_size == n*d*4, "staged feature length")
    x = np.memmap(path, "<f4", mode="r", shape=(n, d))
    panel = x[np.asarray(meta["evaluation_rows"], dtype=np.int64)-1]
    require(hashlib.sha256(panel.tobytes()).hexdigest() == meta["evaluation_sha256"],
            "the 2,000 evaluation features differ from the historical panel")
    return panel


def row_csv(ids):
    return ("row\n" + "".join(f"{i}\n" for i in ids)).encode("ascii")


def prepare(source, work, records, meta, reference):
    work.mkdir(parents=True, exist_ok=True)
    records.mkdir(parents=True, exist_ok=True)
    panels = {"audit-rows.csv": sorted(reference), "evaluation-rows.csv": meta["evaluation_rows"]}
    require(not (records/"input.json").exists() and all(not (work/f).exists() for f in STAGED_FILES),
            "input directory already contains staged files")
    with TemporaryDirectory(dir=work) as tmp:
        tmp = Path(tmp)
        begin = time.monotonic()
        stage_prefix(source, tmp/"input.f32", PREFIX, N, D, SOURCE_N)
        input_s = time.monotonic()-begin
        evaluation_features(tmp/"input.f32", meta)
        for name, ids in panels.items():
            (tmp/name).write_bytes(row_csv(ids))
        for name in STAGED_FILES:
            (tmp/name).chmod(0o444)
            (work/name).hardlink_to(tmp/name)
    save(records/"input.json", staged_record(work, meta, reference, input_s))
    print(f"Prepared {N} rows and two one-based panels for package-native initialization", flush=True)


def staged_record(work, meta, reference, input_s):
    return dict(n=N, dimensions=D, k=K, seed=SEED, epochs=200, distance="euclidean",
        input_sha256=PREFIX, input_stage_seconds=input_s, initialization=INITIALIZATION,
        selection="first 50M rows of 100M mod10 fbin, SHA-256 excludes the header",
        evaluation_rows=meta["evaluation_rows"], evaluation_sha256=meta["evaluation_sha256"],
        audit_queries=sorted(reference), holdout_queries=sorted(reference)[1::2],
        evaluation_ids_sha256=EVAL_IDS, audit_ids_sha256=QUERY_IDS, index_base=1,
        exact_sha256=EXACT, receipt_sha256=RECEIPT, numpy=np.__version__, layout_audit=FULL_AUDIT,
        files={name: identity(work/name) for name in STAGED_FILES})


def preflight(work, records, meta, ref):
    """Bind copied data to this filesystem once, without replacing prior receipts."""
    path = records/"input.json"
    if not path.exists():
        info = staged_record(work, meta, ref, None)
        feature = work/"input.f32"
        require(info["files"]["input.f32"][2] == N*D*4, "staged feature length")
        check_files(work, info, meta, ref)
        checksum = hashlib.sha256()
        with feature.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 24), b""):
                checksum.update(block)
        require(checksum.hexdigest() == PREFIX, "raw feature prefix SHA-256 mismatch")
        evaluation_features(feature, meta)
        check_files(work, info, meta, ref)
        records.mkdir(parents=True, exist_ok=True)
        save(path, info)
    verify(work, records, meta, ref)
    print(f"Verified local staging for {N} rows and both panels.", flush=True)


def verify(work, records, meta, ref):
    receipt = json.loads((records/"input.json").read_text())
    require(receipt["input_sha256"] == PREFIX and
            receipt.get("layout_audit") == FULL_AUDIT and
            receipt.get("initialization") == INITIALIZATION and
            set(receipt["files"]) == set(STAGED_FILES) and
            receipt["exact_sha256"] == EXACT and receipt["receipt_sha256"] == RECEIPT and
            receipt["evaluation_sha256"] == meta["evaluation_sha256"] and
            receipt["audit_ids_sha256"] == QUERY_IDS and receipt["evaluation_ids_sha256"] == EVAL_IDS and
            receipt["evaluation_rows"] == meta["evaluation_rows"] and
            receipt["audit_queries"] == sorted(ref) and receipt["holdout_queries"] == sorted(ref)[1::2],
            "wrong input receipt")
    check_files(work, receipt, meta, ref)


def check_files(work, receipt, meta, ref):
    for name, rows in (("audit-rows.csv", sorted(ref)),
                       ("evaluation-rows.csv", meta["evaluation_rows"])):
        expected = row_csv(rows)
        with (work/name).open("rb") as panel:
            require(panel.read(len(expected) + 1) == expected, "changed panel IDs")
    for name in STAGED_FILES:
        require(identity(work/name) == receipt["files"][name],
                f"staged file changed: {name}. For a copy, use preflight with fresh records.")


def recall(ref, observed, n=N, k=K):
    require(ref and ref.keys() == observed.keys() and len(ref) % 2 == 0, "wrong query panel")
    hits = [len(observed[q] & ref[q]) for q in sorted(ref)]
    mean = sum(hits)/(len(hits)*k)
    holdout = sum(hits[1::2])/(len(hits)//2*k)
    return dict(queries=len(hits), reference_rows=n, k=k, hits=hits,
        mean_recall=mean, min_recall=min(hits)/k, passed=min(mean, holdout) > .99,
        screen_recall=sum(hits[0::2])/(len(hits)//2*k),
        holdout_queries=len(hits)//2, holdout_recall=holdout,
        holdout_rule="even positions after sorting the one-based query IDs")


def ranks(x):
    distance = cdist(x, x, "sqeuclidean")
    np.fill_diagonal(distance, np.inf)
    order = np.argsort(distance, axis=1, kind="stable")
    rank = np.empty(order.shape, dtype=np.int32)
    rank[np.arange(len(order))[:,None], order] = np.arange(1, len(order)+1)
    return rank, order


def quality(x, y, scales=(10,30,100)):
    require(len(x) == len(y) and np.isfinite(x).all() and np.isfinite(y).all(), "incomplete panel")
    n = len(x)
    rx, ox = ranks(x)
    ry, oy = ranks(y)
    result = {}
    for k in scales:
        require(0 < 2*k < n, "panel too small")
        xr = np.take_along_axis(rx, oy[:,:k], axis=1)
        yr = np.take_along_axis(ry, ox[:,:k], axis=1)
        denom = n*k*(2*n-3*k-1)
        result[str(k)] = dict(
            trustworthiness=1-2*int(np.maximum(xr-k,0).sum())/denom,
            continuity=1-2*int(np.maximum(yr-k,0).sum())/denom,
            preservation=float(np.mean(xr <= k)))
    return result


def coordinates(path, n, rows, block=BLOCK):
    require(path.stat().st_size == 8*n, "wrong layout size")
    before = identity(path)
    digest = hashlib.sha256()
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    low_at, high_at = np.zeros(2,dtype=int), np.zeros(2,dtype=int)
    radius, farthest = -1., 0
    panel = np.empty((len(rows),2), dtype="<f4")
    ids = np.asarray(rows,dtype=np.int64)-1
    require(len(ids) and np.all(np.diff(ids) > 0) and 0 <= ids[0] <= ids[-1] < n, "layout panel")
    with path.open("rb") as stream:
        for start in range(0,n,block):
            count = min(block,n-start)
            raw = stream.read(8*count)
            require(len(raw) == count*8, "short layout read")
            digest.update(raw)
            chunk = np.frombuffer(raw,"<f4").reshape(count,2)
            require(np.isfinite(chunk).all(), "nonfinite coordinate in the full layout")
            left, right = np.searchsorted(ids, [start, start+count])
            panel[left:right] = chunk[ids[left:right] - start]
            for col in (0,1):
                vals = chunk[:,col]
                a, b = int(vals.argmin()), int(vals.argmax())
                if vals[a] < lo[col]:
                    lo[col], low_at[col] = vals[a], start+a+1
                if vals[b] > hi[col]:
                    hi[col], high_at[col] = vals[b], start+b+1
            d2 = np.einsum("ij,ij->i", chunk, chunk, dtype=np.float64)
            i = int(d2.argmax())
            if d2[i] > radius:
                radius, farthest = float(d2[i]), start+i+1
    require(identity(path) == before and (hi > lo).all(), "layout changed or has a constant axis")
    return panel, dict(rows=n, dimensions=2, bytes=8*n, sha256=digest.hexdigest(),
        all_finite=True, finite_rows=n, coordinate_min=lo.tolist(), coordinate_max=hi.tolist(),
        minimum_rows=low_at.tolist(), maximum_rows=high_at.tolist(),
        maximum_radius_from_origin=radius**.5, maximum_radius_row=farthest, row_index_base=1)


def overlap_summary(neighbors, reference, n, k, digest):
    """Recompute all per-query evidence from ordered one-based 2D IDs."""
    queries = sorted(reference)
    require(len(neighbors) == len(queries) and len(queries) >= 2, "missing layout queries")
    hits = []
    for q, ids in zip(queries, neighbors):
        require(len(ids) == k and all(type(j) is int and 1 <= j <= n for j in ids)
                and len(set(ids)) == k and q not in ids, "invalid layout neighbor IDs")
        hits.append(len(reference[q].intersection(ids)))
    return dict(protocol=FULL_AUDIT, k=k, reference_rows=n, queries=queries,
                layout_sha256=digest, reference_sha256=EXACT, query_ids_sha256=hash_ids(queries),
                neighbors=neighbors, hits=hits, total_hits=sum(hits), total_slots=k*len(hits),
                queries_with_hits=sum(h > 0 for h in hits), holdout_hits=sum(hits[1::2]),
                holdout_slots=k*len(hits[1::2]), ties="ascending one-based input ID")


def full_overlap(path, n, reference, digest, k=K, block=BLOCK):
    """Search the full 2D layout in blocks. Keep k+1 after self exclusion to flag ties."""
    queries = sorted(reference)
    require(n >= k+2 and k > 0 and block > 0 and len(queries) >= 2 and
            1 <= queries[0] <= queries[-1] <= n and path.stat().st_size == n*8,
            "invalid full-layout audit dimensions")
    query_ids = np.asarray(queries, dtype=np.int64)
    with path.open("rb") as stream:
        starts = np.empty((len(queries), 2), dtype=np.float64)
        for i, q in enumerate(queries):
            stream.seek((q-1)*8)
            starts[i] = np.frombuffer(stream.read(8), "<f4")
        stream.seek(0)
        observed = hashlib.sha256()
        best = [(np.empty(0), np.empty(0, dtype=np.int64)) for _ in queries]
        for first in range(0, n, block):
            count = min(n-first, block)
            raw = stream.read(count*8)
            observed.update(raw)
            points = np.frombuffer(raw, "<f4").reshape(count, 2).astype(np.float64)
            width = min(count, k+3)
            _, local = cKDTree(points, leafsize=128).query(starts, k=width, eps=0)
            for i, idx in enumerate(local.reshape(len(queries), width)):
                def candidates(ix):
                    ids = ix + first + 1
                    offsets = points[ix] - starts[i]
                    d2 = offsets[:, 0]**2 + offsets[:, 1]**2
                    d2[ids == query_ids[i]] = np.inf
                    return d2, ids
                d2, ids = candidates(idx)
                # The tree can select arbitrary tied rows. A boundary tie
                # requires scanning that block to enforce global ID order.
                if width < count and (ids[-1] == query_ids[i] or d2[-1] <= np.partition(d2, k)[k]):
                    d2, ids = candidates(np.arange(count, dtype=np.int64))
                    keep = d2 <= np.partition(d2, k)[k]
                    d2, ids = d2[keep], ids[keep]
                old_d2, old_ids = best[i]
                d2, ids = np.concatenate((old_d2, d2)), np.concatenate((old_ids, ids))
                take = np.lexsort((ids, d2))[:k+1]
                best[i] = d2[take], ids[take]
            del points
    require(observed.hexdigest() == digest, "full-layout checksum mismatch")
    result = overlap_summary([ids[:k].tolist() for _, ids in best], reference, n, k, digest)
    result["cutoff_ties"] = [bool(d[k-1] == d[k]) for d, _ in best]
    return result


def scored_coordinates(path, n, rows, reference):
    before = identity(path)
    panel, report = coordinates(path, n, rows)
    report["full_layout"] = full_overlap(path, n, reference, report["sha256"])
    require(identity(path) == before, "layout changed during quality audit")
    return panel, report


def saved_graph_overlap(layout, ids, rows, fit, method, digest, n, k=K):
    """Compare the original graph links for the panel with neighbors in the entire layout."""
    require(fit["method"] == method and fit["n"] == n and fit["k"] == k and
            fit["feature_sha256"] == PREFIX and fit["layout"]["sha256"] == digest,
            "fit and scored layout differ")
    stamp = identity(ids)
    require(stamp[2] == 4*n*k and len(rows) >= 2 and rows == sorted(set(rows))
            and 1 <= rows[0] <= rows[-1] <= n, "invalid saved graph or evaluation rows")
    checksum = hashlib.sha256()
    reference = {}
    with ids.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            checksum.update(chunk)
        require(checksum.hexdigest() == fit["graph"]["ids_sha256"], "saved graph checksum")
        for q in rows:
            stream.seek((q-1)*k*4)
            links = set(np.frombuffer(stream.read(k*4), "<u4").tolist())
            require(len(links) == k and q not in links and min(links) >= 1 and
                    max(links) <= n, "invalid saved graph neighbor")
            reference[q] = links
    result = full_overlap(layout, n, reference, digest, k=k)
    require(identity(ids) == stamp, "saved graph changed during scoring")
    # This panel uses all evaluation rows. The exact-query split does not apply.
    result.pop("holdout_hits")
    result.pop("holdout_slots")
    result["reference_sha256"] = checksum.hexdigest()
    result["reference"] = "original one-based graph IDs before any neighbor repair"
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    for action in ("prepare", "preflight", "score", "recall"):
        sub = commands.add_parser(action)
        if action == "prepare":
            sub.add_argument("source",type=Path)
        sub.add_argument("work",type=Path)
        sub.add_argument("records",type=Path)
        sub.add_argument("--receipt",type=Path,default=asset("input-receipt.json"))
        sub.add_argument("--exact",type=Path,default=asset("exact-50m.csv"))
        if action in ("score", "recall"):
            sub.add_argument("--output",type=Path)
            if action == "score":
                sub.add_argument("method",choices=("tsne","umap"))
                sub.add_argument("--saved-graph-ids", type=Path,
                                 help="Original ID file for a file-backed fit with fit.json")
            sub.add_argument("result",type=Path)
    a = p.parse_args()
    meta, ref = historical(a.receipt, a.exact)
    if a.action == "prepare":
        prepare(a.source, a.work, a.records, meta, ref)
        return
    if a.action == "preflight":
        preflight(a.work, a.records, meta, ref)
        return
    verify(a.work, a.records, meta, ref)
    if a.action == "recall":
        report = recall(ref, neighbor_rows(a.result, n=N, k=K), n=N, k=K)
        report.update(reference_sha256=EXACT, audit_ids_sha256=QUERY_IDS,
                      candidate_sha256=hashlib.sha256(a.result.read_bytes()).hexdigest())
        out = a.output or a.records/"recall.json"
    else:
        features = evaluation_features(a.work/"input.f32", meta)
        y, report = scored_coordinates(a.result, N, meta["evaluation_rows"], ref)
        if a.saved_graph_ids:
            fit = json.loads((a.result.parent/"fit.json").read_text())
            report["saved_graph"] = saved_graph_overlap(
                a.result, a.saved_graph_ids, meta["evaluation_rows"], fit, a.method,
                report["sha256"], N)
        metrics = quality(features,y)
        report.update(method=a.method, evaluated_rows=len(y), metrics=metrics,
            k=K, trustworthiness=metrics["30"]["trustworthiness"],
            continuity=metrics["30"]["continuity"], preserve_at_30=metrics["30"]["preservation"],
            scope="exact_within_common_evaluation_rows", ties="ascending one-based input ID",
            evaluation_ids_sha256=EVAL_IDS, evaluation_features_sha256=meta["evaluation_sha256"],
            evaluation_layout_sha256=hashlib.sha256(y.tobytes()).hexdigest())
        if a.method in ("tsne", "umap"):
            report["initialization"] = INITIALIZATION
        out = a.output or a.records/(a.method+"-quality.json")
    verify(a.work, a.records, meta, ref)
    report.update(input_sha256=PREFIX, numpy=np.__version__)
    save(out, report)
    print(out, flush=True)


if __name__ == "__main__":
    main()
