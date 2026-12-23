"""One cuML call from raw resident features. No precomputed KNN or PCA."""
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import sys
import time

import numpy as np

from score import order, score
from worker import UMAP_CONTROLS, check_fuzzy_graph, write_layout

HERE = Path(__file__).resolve().parent
N = 50_000_000
SAMPLE = 262_144
START_HASH = "eb1f7053ee70e4353e53fa23e46c5a0293a79ff72a8b9a2f2fce8f533269f1ec"
SMALL_HASH = "6a25b8e4e20276771979edbce54b519f4e46e634e25f60a5ab852e7b99fc19a3"
BUILD = dict(knn_n_clusters=32, knn_overlap_factor=4, nnd_graph_degree=64,
             nnd_intermediate_graph_degree=128, nnd_max_iterations=20,
             nnd_termination_threshold=0.0001)


def require(test, reason):
    if not test:
        raise RuntimeError(reason)


def mark(out, phase, **kw):
    t = time.monotonic()
    info = dict(phase=phase, monotonic=t, **kw)
    s = json.dumps(info, allow_nan=False)
    (out / "phase.tmp").write_text(s)
    (out / "phase.tmp").replace(out / "phase.json")
    print(s, flush=True)
    return t


def pins():
    physical = {}
    for c in sorted(os.sched_getaffinity(0)):
        d = Path(f"/sys/devices/system/cpu/cpu{c}/topology")
        key = tuple((d / k).read_text().strip()
                    for k in ("physical_package_id", "core_id"))
        physical.setdefault(key, c)
    cpus = list(physical.values())[:8]
    require(len(cpus) == 8, "Eight distinct physical cores required")
    os.sched_setaffinity(0, cpus)
    return cpus


def features(path, n, receipt):
    # The private bucket contains the 100M stride-ten source.
    # The development fixture is its previously verified 50M prefix.
    source_rows = 100_000_000 if n == N else N
    require(path.stat().st_size == 8 + source_rows * 384, "Source byte count")
    with path.open("rb") as f:
        require(struct.unpack("<II", f.read(8)) == (source_rows, 96), "Header")
        x = np.fromfile(f, dtype="<f4", count=n * 96).reshape(n, 96)
    digest = hashlib.sha256(memoryview(x).cast("B")).hexdigest()
    expected = receipt["prefix_sha256"] if n == N else SMALL_HASH
    require(digest == expected, "Wrong Deep1B prefix or row order")
    return x, digest


def initializer(path, n):
    rng = np.random.default_rng(42)
    digest = hashlib.sha256()
    with path.open("xb") as f:
        for i in range(0, n, SAMPLE):
            values = rng.random((min(n-i, SAMPLE), 2), dtype=np.float32)
            values *= 20
            values -= 10
            digest.update(values)
            values.tofile(f)
    if n == N:
        require(digest.hexdigest() == START_HASH, "Wrong starting positions")
    return digest.hexdigest()


def callbacks():
    from cuml.internals import GraphBasedDimRedCallback

    class Audit(GraphBasedDimRedCallback):
        def __init__(self):
            super().__init__()
            self.prep = []
            self.ends = []
            self.steps = []

        def on_preprocess_end(self, positions):
            self.prep.append(time.monotonic())

        def on_epoch_end(self, positions):
            self.steps.append(time.monotonic())

        def on_train_end(self, positions):
            self.ends.append(time.monotonic())

    return Audit()


def run(path, out, smoke=False):
    cpus = pins()
    import cupy as cp
    import cuml
    import cuvs
    from cuml.manifold import UMAP

    n, epochs, g = (SAMPLE, 8, 1) if smoke else (N, 200, 8)
    versions = dict(cuml=cuml.__version__, cuvs=cuvs.__version__,
                    cupy=cp.__version__)
    require(versions == dict(cuml="26.12.00", cuvs="26.12.00", cupy="14.2.0"),
            f"Unexpected runtime {versions}")
    require(cp.cuda.runtime.getDeviceCount() == g, "Wrong card count")
    devices = [cp.cuda.runtime.getDeviceProperties(i)["name"].decode()
               for i in range(g)]
    require(smoke or all("RTX PRO 6000" in d and "Blackwell" in d
                         for d in devices), "Wrong GPU model")
    receipt = json.loads((HERE / "input-receipt.json").read_text())
    mark(out, "input", n=n, cpus=cpus, versions=versions, devices=devices)
    t = time.monotonic()
    x, digest = features(path, n, receipt)
    input_s = time.monotonic() - t
    t = time.monotonic()
    init_path = out / "start.bin"
    init_digest = initializer(init_path, n)
    init_s = time.monotonic() - t
    observer = callbacks()
    cp.cuda.runtime.deviceSynchronize()
    mark(out, "fit", input_sha256=digest, init_sha256=init_digest,
         input_s=input_s, init_creation_s=init_s, build=BUILD)
    begin = time.monotonic()
    start = np.fromfile(init_path, dtype="<f4").reshape(n, 2)
    require(np.isfinite(start).all(), "Invalid initialization")
    model = UMAP(**UMAP_CONTROLS, n_epochs=epochs, init=start,
                 output_type="cupy", device_ids="all", build_algo="nn_descent",
                 build_kwds=BUILD.copy(), callback=observer)
    loaded = time.monotonic()
    y = model.fit_transform(x)
    cp.cuda.runtime.deviceSynchronize()
    end = time.monotonic()
    mark(out, "audit", elapsed_s=end-begin, epochs_observed=len(observer.steps))
    require((len(observer.prep), len(observer.steps), len(observer.ends))
            == (1, epochs, 1), "Incomplete optimizer callback sequence")
    require(begin <= observer.prep[0] <= observer.steps[0]
            <= observer.steps[-1] <= observer.ends[0] <= end, "Callback order")
    require(model._knn_indices is None and model._knn_dists is None
            and model._n_neighbors == 31, "Unexpected KNN route")
    require(model._raw_data.shape == (n, 96), "Unexpected fit size")
    layout = write_layout(cp, y, n, out)
    layout.pop("layout_path")
    xy = np.memmap(out / "layout.f32", dtype="<f4", mode="r", shape=(n, 2))
    rows = (np.arange(2000) if smoke else
            np.array(receipt["evaluation_rows"], dtype=np.int64)-1)
    require(len(set(rows)) == 2000 and min(rows) >= 0 and max(rows) < n,
            "Evaluation population mismatch")
    quality = score(xy, rows, order(x[rows]), k=30)
    require(all(np.isfinite(quality[k]) for k in
                ("preserve_at_30", "trustworthiness")), "Invalid scores")
    np.save(out / "evaluation-layout.npy", xy[rows])
    # Audit the public fuzzy graph after timing. It is not the directed KNN.
    graph = check_fuzzy_graph(model.graph_, n)
    result = dict(scope="local_smoke" if smoke else "figure6_integrated",
                  rows=n, features=96, epochs=epochs, controls=UMAP_CONTROLS,
                  build_algo=model.build_algo, build_kwds=BUILD,
                  device_ids=model.device_ids, devices=devices, cpus=cpus,
                  input_sha256=digest, init_sha256=init_digest,
                  input_seconds=input_s, init_creation_seconds=init_s,
                  init_load_and_constructor_s=loaded-begin,
                  synchronized_fit_transform_s=end-loaded, total_s=end-begin,
                  fit_start=begin, fit_end=end, preprocess_end=observer.prep[0],
                  callback_epochs=len(observer.steps), callbacks=observer.steps,
                  quality=quality, graph=graph, **layout, versions=versions,
                  driver=cp.cuda.runtime.driverGetVersion(),
                  runtime=cp.cuda.runtime.runtimeGetVersion(),
                  hwm_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  audit_and_export_s=time.monotonic()-end)
    (out / "fit.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    mark(out, "verified", quality=quality, layout_sha256=layout["layout_sha256"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--local-smoke"]:
        output = Path("fixture")
        output.mkdir()
        run(Path("/input.fbin"), output, True)
    elif len(sys.argv) == 1:
        run(Path("/data/base.mod10.100000000.fbin"), Path("scratch"))
    else:
        raise SystemExit("Run without arguments or use --local-smoke")
