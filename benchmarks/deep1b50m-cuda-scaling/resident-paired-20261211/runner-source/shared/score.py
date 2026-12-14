"""Score paired output layouts on a common exact within-sample reference."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist


def order(x):
    d = cdist(x, x, "sqeuclidean")
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1, kind="stable")


def reference(x, size=2000):
    rows = np.sort(np.random.default_rng(42030).choice(len(x), min(size, len(x)), replace=False))
    return rows, order(x[rows])


def score(layout, rows, high, k=30):
    low = order(layout[rows])[:, :k]
    rank = np.argsort(high, axis=1) + 1
    n = len(rows)
    rank_at_low = np.take_along_axis(rank, low, axis=1)
    return dict(
        evaluated_rows=n, k=k,
        trustworthiness=1 - 2 * np.maximum(rank_at_low - k, 0).sum() / (n * k * (2 * n - 3 * k - 1)),
        preserve_at_30=float(np.mean(rank_at_low <= k)),
        scope="exact_within_common_evaluation_rows",
    )


def read_array(path, rows, columns):
    if path.stat().st_size != rows * columns * 4:
        raise ValueError(f"Unexpected float32 array size: {path}")
    return np.memmap(path, dtype="<f4", mode="r", shape=(rows, columns))


if __name__ == "__main__":
    path, n, p, output = sys.argv[1:5]
    n, p = int(n), int(p)
    rows, ranking = reference(read_array(Path(path), n, p))
    result = {name: score(read_array(Path(name), n, 2), rows, ranking)
              for name in sys.argv[5:]}
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
