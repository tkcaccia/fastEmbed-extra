"""Audit every packed reference and every query before the single-card run."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

src, root, work = map(Path, sys.argv[1:])
study = json.loads((Path(__file__).resolve().parent.parent / "routes.json").read_text())
exact = study["exact"]
arm = study["shards"]["4"]
policy = arm["arms"]["balanced-copy0-target0.999"]
x = np.memmap(src, "<f4", "r", offset=8, shape=(1_000_000,96))
gold = np.fromfile(root/"gold.i32", "<i4").reshape(1536, 30)
q = np.fromfile(root/"q.i32", "<i4")
masks = np.fromfile(work/"masks", "u1")
owner = np.full(len(x), -1, dtype=np.int8)

def check(ok, message):
    if not ok:
        raise ValueError(message)

check(sha256(x).hexdigest() == exact["input_sha256"], "input changed")
check(sha256(q.astype("<i8")).hexdigest() == exact["query_sha256"], "query IDs")
check(sha256(gold).hexdigest() == exact["gold_sha256"], "reference changed")
check(sha256((root/"4-centers.bin").read_bytes()).hexdigest() ==
      arm["centers_sha256"], "centers changed")
check(np.array_equal(x[q], np.fromfile(work/"queries", "<f4").reshape(-1,96)),
      "reference queries")
check(len(masks) == len(x) and np.all((masks > 0) & (masks < 16)), "invalid masks")
for j in range(4):
    ids = np.fromfile(work/f"{j}.map", "<i4")
    check(len(ids) == policy["reference_rows"][j], "wrong shard size")
    check(np.all((ids >= 0) & (ids < len(x))) and np.all(np.diff(ids) > 0),
          "invalid or unsorted map")
    check(np.all(owner[ids] == -1), "repeated reference")
    check(np.array_equal(x[ids], np.fromfile(work/f"{j}.ref", "<f4").reshape(-1,96)),
          "wrong reference packing")
    selected = q[(masks[q] >> j & 1) > 0]
    check(np.array_equal(x[selected], np.fromfile(work/f"{j}.query",
          "<f4").reshape(-1,96)), "wrong adaptive queries")
    owner[ids] = j
check(np.all(owner >= 0), "unassigned vectors")
check(np.all((masks >> owner) & 1), "missing query owner")
hits = (masks[q,None] >> owner[gold]) & 1
for stage, rows in [("screen",hits[:512]), ("heldout",hits[512:])]:
    expected = round(policy[stage] * rows.size)
    if stage == "screen" and rows.sum() == expected - 1:
        # The calibration cutoff was fitted with a BLAS dot product. The
        # scalar C++ distance sum can land on the other side of that tie.
        tied = 363
        prices = np.fromfile(root/"4-policy.bin", "<f8")
        centers = np.fromfile(root/"4-centers.bin", "<f8").reshape(4,96)
        d = ((x[q[tied]] - centers)**2).sum(axis=1)
        adjusted = d + prices[:4]
        margin = (adjusted[2] - adjusted.min()) / d[adjusted.argmin()]
        check(q[tied] == 350220 and abs(margin - prices[-1]) < 1e-12 and
              masks[q[tied]] == 9 and np.sum(owner[gold[tied]] == 2) == 1,
              "unexpected calibration boundary")
        print("One omitted shard at the fitted cutoff on query row 350220")
    else:
        check(rows.sum() == expected, "changed coverage")
    print(stage, "routing upper bound", rows.mean())
