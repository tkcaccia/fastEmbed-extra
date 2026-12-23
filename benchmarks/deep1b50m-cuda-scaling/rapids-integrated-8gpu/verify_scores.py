"""Recompute metrics from the 50M layout independently of the cuML worker."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from launch import SHARED, LOCK, require


def ranks(x):
    """Direct squared differences and stable ordering, with self last."""
    x = x.astype(np.float64)
    ordered = np.empty((len(x), len(x)), dtype=np.int32)
    for i in range(len(x)):
        delta = x - x[i]
        d = np.einsum("ij,ij->i", delta, delta)
        d[i] = np.inf
        ordered[i] = np.argsort(d, kind="stable")
    return ordered


def metrics(x, y, k=30):
    n = len(x)
    high = ranks(x)
    low = ranks(y)[:, :k]
    rank = np.empty_like(high)
    rank[np.arange(n)[:, None], high] = np.arange(1, n + 1)
    r = rank[np.arange(n)[:, None], low]
    total = int(np.maximum(r - k, 0).sum())
    return dict(trustworthiness=1 - (2 * total) / (n * k * (2*n - 3*k - 1)),
                preserve_at_30=np.count_nonzero(r <= k) / (n*k))


def verify(source, results):
    meta = SHARED / "input-receipt.json"
    require(hashlib.sha256(meta.read_bytes()).hexdigest() == LOCK[meta.name], "Evaluation rows")
    m = json.loads(meta.read_text())
    n, p = m["rows"], m["dimensions"]
    rows = np.array(m["evaluation_rows"]) - 1
    require(len(np.unique(rows)) == len(rows) == 2000 and rows.min() >= 0
            and rows.max() < n, "Bad row selection")
    with source.open("rb") as f:
        require(struct.unpack("<II", f.read(8)) == (n, p), "Expected the 50M subset")
        h = hashlib.sha256()
        for block in iter(lambda:f.read(16*1024**2), b""):
            h.update(block)
        require(h.hexdigest() == m["prefix_sha256"], "Wrong source")
    x = np.memmap(source, "<f4", "r", offset=8, shape=(n, p))
    f = json.loads((results / "fit.json").read_text())
    layout = results / "layout.f32"
    require(layout.stat().st_size == 8*n, "Wrong layout size")
    y = np.memmap(layout, "<f4", "r", shape=(n, 2))
    h = hashlib.sha256()
    for i in range(0,n,1_000_000):
        block = y[i:i+1_000_000]
        require(np.isfinite(block).all(), "Missing coordinates")
        h.update(memoryview(block).cast("B"))
    require(h.hexdigest()==f["layout_sha256"], "Layout digest")
    require(np.array_equal(y[rows], np.load(results/"evaluation-layout.npy",
                                            allow_pickle=False)), "Wrong evaluation layout")
    checks = metrics(x[rows], y[rows])
    for k,v in checks.items():
        require(abs(v-f["quality"][k])<1e-12, f"Different {k}")
    return dict(rows=n, evaluated_rows=len(rows), k=30, **checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stride10_fbin",type=Path)
    p.add_argument("results",type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.stride10_fbin,args.results),indent=2))
