"""Regenerate the Figure 6 KNN reference outside all benchmark timers.

python3 -B knn-reference.py WORK GOLD

WORK/input.f32 comes from inputs.py prepare. GOLD and GOLD.queries contain
zero-based little-endian int32 IDs in query order, without file headers.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from inputs import D, K, N, PREFIX, asset, historical, identity, require

QUERY_SHA = "bfeace7ab1899b41f5b4ea5506b407126701c8c4205214080e5c2d8382df8bdc"
GOLD_SHA = "dfc395311e5a298119f36f55dd647077943a0ed2bf9b5cd6de1394011e29cd32"


def queries():
    meta, ref = historical(asset("input-receipt.json"), asset("exact-50m.csv"))
    excluded = set(ref).union(meta["evaluation_rows"])
    domain = f"fastEmbedR Deep1B 50M independent 1024 audit v1|{PREFIX}|"
    fresh, counter = set(), 0
    while len(fresh) < 1024:
        raw = hashlib.sha256(f"{domain}{counter}".encode("ascii")).digest()
        counter += 1
        v = int.from_bytes(raw[:8], "big")
        if v < (2**64 // N) * N and v % N + 1 not in excluded:
            fresh.add(v % N + 1)
    # Odd one-based positions in the first panel screen, even positions test.
    q = np.asarray(sorted(ref) + sorted(fresh), dtype="<i4") - 1
    q = q.astype("<i4", copy=False)
    require(hashlib.sha256(q).hexdigest() == QUERY_SHA, "query panel changed")
    return q


def integers(row):
    # Every finite float32 is an integer multiple of 2**-149.
    for value in row:
        num, den = float(value).as_integer_ratio()
        yield num << (150 - den.bit_length())


def exact_row(x, query, shortlist, cutoff):
    a = tuple(integers(x[query]))
    def key(i):
        return sum((u-v)**2 for u, v in zip(a, integers(x[i]))), i
    ranked = sorted(key(i) for i in shortlist)
    # For <=96 features with squared norm <=2 the absolute error of a
    # direct float64 sum of squared differences is below 1e-12. Certify
    # rank 31 too. In an all-zero tie the scan kept the lowest IDs.
    if len(shortlist) < len(x)-1 and cutoff != 0:
        require(cutoff - ranked[K][0] * 2.0**-298 > 2e-12,
                "unresolved boundary, check the full tied neighborhood")
    return [i for _, i in ranked[:K]]


def reference(x, q, block=32768, batch=64):
    """Keep the best 40 per query and rerank using exact integer arithmetic."""
    n, width = x.shape
    require(x.dtype == "<f4" and 0 < width <= D and n > K, "feature shape")
    require(len(q) and np.all((q >= 0) & (q < n)), "query range")
    head = x[q].astype(np.float64)
    keep = min(40, n-1)
    best = np.full((len(q), keep), np.inf)
    ids = np.full(best.shape, n, dtype=np.int32)
    digest = hashlib.sha256()
    for start in range(0, n, block):
        raw = x[start:start+block]
        digest.update(raw)
        data = raw.astype(np.float64)
        require(np.all(np.einsum("ij,ij->i", data, data) <= 2), "norm bound")
        for lo in range(0, len(q), batch):
            rows = cdist(head[lo:lo+batch], data, metric="sqeuclidean")
            for j, row in enumerate(rows, lo):
                if start <= q[j] < start + len(row):
                    row[q[j]-start] = np.inf
                pos = np.flatnonzero(row < best[j, -1])
                if not len(pos):
                    continue
                # All earlier equal-distance rows have smaller IDs.
                d = np.concatenate((best[j], row[pos]))
                ix = np.concatenate((ids[j], pos + start))
                candidates = np.flatnonzero(d <= np.partition(d, keep-1)[keep-1])
                order = np.lexsort((ix[candidates], d[candidates]))
                take = candidates[order[:keep]]
                best[j], ids[j] = d[take], ix[take]
    require(np.isfinite(best).all(), "incomplete reference")
    result = [exact_row(x, r, hits, cutoff)
              for r, hits, cutoff in zip(q, ids, best[:, -1])]
    return np.asarray(result, dtype="<i4"), digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("gold", type=Path)
    args = parser.parse_args()
    source = args.work / "input.f32"
    destination = Path(str(args.gold) + ".queries")
    require(not args.gold.exists() and not destination.exists(), "output exists")
    stamp = identity(source)
    require(stamp[2] == 4*N*D, "staged feature length")
    q = queries()
    x = np.memmap(source, "<f4", mode="r", shape=(N, D))
    gold, sha = reference(x, q)
    require(sha == PREFIX and identity(source) == stamp, "feature input changed")
    require(hashlib.sha256(gold).hexdigest() == GOLD_SHA, "reference mismatch")
    for path, values in [(destination, q), (args.gold, gold)]:
        with path.open("xb") as f:
            f.write(values.tobytes())


if __name__ == "__main__":
    main()
