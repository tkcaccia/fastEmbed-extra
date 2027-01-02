"""Audit Figure 6 file-backed KNN after the CUDA process has exited."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resident-current"))
from inputs import (D, K, N, PREFIX, asset, historical, identity, recall,
                    require, save, verify)


def scan_graph(fit, n, k, block=65536):
    """Validate every directed edge in a single, bounded sequential pass."""
    a = fit / "knn.indices.u32"
    b = fit / "knn.distances.f32"
    require(a.stat().st_size == b.stat().st_size == 4*n*k, "graph length")
    ids = np.memmap(a, "<u4", mode="r", shape=(n, k))
    dist = np.memmap(b, "<f4", mode="r", shape=(n, k))
    digests = [hashlib.sha256(), hashlib.sha256()]
    for lo in range(0, n, block):
        hi = min(lo + block, n)
        i, d = ids[lo:hi], dist[lo:hi]
        require(i.min() > 0 and i.max() <= n and
                not (i == np.arange(lo+1, hi+1)[:, None]).any(),
                f"invalid or self ID in block starting at row {lo+1}")
        require(np.all(np.diff(np.sort(i, axis=1), axis=1) > 0), "duplicate ID")
        require(d.min() >= 0 and np.isfinite(d).all() and
                np.all(np.diff(d, axis=1) >= -1e-6), "distance or rank")
        digests[0].update(i)
        digests[1].update(d)
    return ids, dist, dict(zip((a.name, b.name), (h.hexdigest() for h in digests)))


def check_features(x, ids, dist, ref, evaluation):
    q = np.array(sorted(ref) + list(evaluation), dtype=np.int64) - 1
    observed = {i: set(ids[i-1].tolist()) for i in ref}
    result = recall(ref, observed, n=len(x), k=ids.shape[1])
    error = 0.0
    for lo in range(0, len(q), 64):
        rows = q[lo:lo+64]
        dx = x[rows, None, :].astype(np.float64) - x[ids[rows]-1]
        d = np.sqrt(np.einsum("ijk,ijk->ij", dx, dx))
        require(np.isfinite(d).all(), "nonfinite reference distance")
        error = max(error, float(np.abs(d-dist[rows]).max()))
    require(np.isfinite(error) and error < 1e-4, "Euclidean distance mismatch")
    result["max_distance_error"] = error
    result["distance_queries"] = len(q)
    result["passed"] = (result["passed"] and result["screen_recall"] > .99
                        and min(result["hits"]) > 0)
    return result


def resource_totals(out, fit):
    monitor = out / "monitor"
    report = json.loads((monitor / "resource-audit.json").read_bytes())
    require(report["exit"] == 0 and report["remaining_contexts"] == [],
            "failed run or residual GPU contexts")
    stage = report["stages"]["knn-50m"]
    with (out / "records/idle.csv").open(newline="") as f:
        idle = list(csv.reader(f, skipinitialspace=True))
    keys = [r[0] for r in json.loads((monitor / "devices.json").read_bytes())]
    peaks = stage["peak_per_GPU_MiB"]
    require(fit["width"] in (1, 2, 4, 8) and
            len(set(keys)) == len(peaks) == fit["width"] and
            keys == [r[0] for r in idle] and stage["samples"] > 0,
            "device order, count or samples")
    sampled_ram = stage["peak_sampled_RSS_MiB"]
    require(sampled_ram is not None and 0 < sampled_ram <= 12.8*1024 and
            0 < fit["peak_rss_bytes"] <= int(12.8*2**30) and
            0 < stage["peak_scratch_bytes"] <= 144*2**30 and
            all(0 <= peak-int(r[1]) <= 4736+1536
                for peak, r in zip(peaks, idle)), "resource limit")
    return dict(seconds=fit["wall_s"], ram_gib=sampled_ram/1024,
                process_high_water_gib=fit["peak_rss_bytes"]/2**30,
                total_vram_gib=stage["peak_total_GPU_MiB"]/1024,
                max_card_gib=max(peaks)/1024,
                scratch_gib=stage["peak_scratch_bytes"]/2**30)


def check_builds(fit):
    with Path(__file__).with_name("replay-pins.csv").open(newline="") as f:
        pins = list(csv.DictReader(f))
    packages = fit.get("packages", {})
    require(fit.get("protocol") == "file-backed-knn-replay" and
            set(packages) == {p["package"] for p in pins} == {"faissR", "fastEmbedR"},
            "missing replay build identities")
    for pin in pins:
        pkg = packages[pin["package"]]
        require(pkg.get("revision") == pin["revision"] and
                pkg.get("version") == pin["version"] and
                re.fullmatch("[a-f0-9]{64}", str(pkg.get("native_sha256"))),
                f"wrong build identity for {pin['package']}")
    return packages


def audit(work, records, out):
    meta, ref = historical(asset("input-receipt.json"), asset("exact-50m.csv"))
    verify(work, records, meta, ref)
    folder = out / "fit"
    fit = json.loads((folder / "knn.json").read_bytes())
    require(fit["fit_checks_passed"] and fit["validated"] and
            fit["workers"] == 8 and fit["seed"] == 42 and
            fit["limit"] == dict(ram=int(12.8*2**30), vram=int(4.625*2**30)) and
            fit["input_sha256"] == PREFIX and
            fit["n"] == N and fit["k"] == K and fit["backend"] == "cuda" and
            fit["storage"] == "file-backed" and fit["provider"] == "faissR",
            "wrong fit")
    packages = check_builds(fit)
    resources = resource_totals(out, fit)
    stamps = {p: identity(p) for p in (folder / "knn.indices.u32",
                                      folder / "knn.distances.f32")}
    ids, distances, hashes = scan_graph(folder, N, K)
    x = np.memmap(work / "input.f32", "<f4", mode="r", shape=(N, D))
    quality = check_features(x, ids, distances, ref, meta["evaluation_rows"])
    verify(work, records, meta, ref)
    require(all(identity(p) == stamp for p, stamp in stamps.items()),
            "graph changed during audit")
    result = dict(cards=fit["width"], rows=N, edges=N*K, hashes=hashes,
                  protocol=fit["protocol"], packages=packages,
                  resources=resources, quality=quality)
    save(out / "records/knn-audit.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))
    require(quality["passed"], "recall checks failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "records", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.work, args.records, args.out)
