"""Check coordinated, file-backed CUDA UMAP. This is separate from Figure 6."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
MONITOR = HERE.parent / "compute-qualification" / "monitor.py"
audit = SimpleNamespace(**runpy.run_path(str(HERE.parent / "resident-current" / "inputs.py")))
check = audit.require


def digest(path):
    before = audit.identity(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    check(before == audit.identity(path) and before[2] > 0, "missing or unstable input or output")
    return h.hexdigest()


def vector(x):
    return x if isinstance(x, list) else [x]


def verify(x, n, cards):
    p, s, r = x["parameters"], x["spectral"], x["optimizer"]
    check(x["rows"] == n and x["cards"] == cards and vector(p["devices"]) == list(range(cards))
          and x["backend"] == "native_cuda_umap_coordinated_nccl", "wrong device route")
    check(p["n_epochs"] == 200 and p["seed"] == 42 and p["n.cores"] == 8
          and p["resumed_from_epoch"] == p["checkpoint_every"] == 0
          and p["graph_mode"] == "fuzzy" and p["graph_storage"] == "reciprocal"
          and p["spectral_compression"] and p["negative_sample_rate"] == 5, "wrong fit settings")
    check(s["backend_used"] == "native_cuda_partially_cached_spectral" and s["basis_residency"] == "cuda"
          and s["iterations"] == 50 and s["graph_passes"] == 52 and s["resumed_iterations"] == 0
          and s["cuda_streamed_edges_per_multiply"] > 0
          and s["cuda_cached_edges"] + s["cuda_streamed_edges_per_multiply"] == x["edges"],
          "expected fresh, partially cached GPU spectral initialization")
    check(r["scheduled_pair_updates"] and r["graph_feeder"] == "concurrent_reciprocal_pairs"
          and r["positive_updates_this_call"] > 0 and r["negative_draws_this_call"] > 0
          and (cards == 1 or r["synchronization_seconds"] > 0), "missing scheduled optimizer")
    owned = vector(r["owner_active_edges"])
    uploads = vector(r["per_device_graph_upload_bytes"])
    cached = vector(r["per_device_graph_cache_bytes"])
    check(len(owned) == len(uploads) == len(cached) == cards and min(owned) > 0
          and sum(owned) == r["active_directed_edges"] <= x["edges"] <= 60*n
          and x["visits"] == sum(owned)*200
          and vector(r["per_device_edge_visits"]) == [v*200 for v in owned]
          and vector(r["per_device_row_visits"]) == [n//cards*200]*cards, "owner counts")
    check(min(cached) >= 0 and min(uploads) > 0 and sum(uploads) == r["graph_upload_payload_bytes"]
          == 8*r["pair_records_uploaded"] + 16*r["pair_blocks_uploaded"], "transfer accounting")
    check(max(s["cuda_workspace_estimate_bytes"], r["device_buffer_bytes"] + max(cached))
          <= x["limit"]["vram"] and max(r["estimated_peak_ram_bytes"], s["memory_bytes_estimate"])
          <= x["limit"]["ram"], "workspace estimate above limit")
    check(x["fit_seconds"] >= x["graph_seconds"] + x["spectral_seconds"] > 0
          and min(x["graph_seconds"], x["spectral_seconds"]) > 0, "invalid fit timing")
    return {k: r[k] for k in ("active_directed_edges", "positive_updates_this_call",
                              "negative_draws_this_call", "delta_scale")}


def check_knn(features, files, ref):
    q = np.array(sorted(ref), dtype=np.int64) - 1
    x = np.memmap(features, "<f4", "r", shape=(audit.N, audit.D))
    ids = np.memmap(files[0], "<u4", "r", shape=(audit.N, 30))[q].astype(np.int64) - 1
    distances = np.memmap(files[1], "<f4", "r", shape=(audit.N, 30))[q]
    check(ids.min() >= 0 and ids.max() < audit.N and not (ids == q[:, None]).any()
          and (np.diff(np.sort(ids, axis=1)) > 0).all(), "invalid sampled KNN IDs")
    error = np.linalg.norm(x[ids].astype("f8") - x[q, None, :], axis=2) - distances
    check(np.max(np.abs(error)) < 1e-4, "saved distances differ from Euclidean feature distances")
    result = audit.recall(ref, {int(i+1): set(row+1) for i, row in zip(q, ids)})
    return dict(mean=result["mean_recall"], held_out=result["holdout_recall"],
                max_distance_error=float(np.max(np.abs(error))))


def main(args):
    prefix = args.prefix.resolve()
    files = [Path(str(prefix) + ext) for ext in (".indices.u32", ".distances.f32")]
    n = files[0].stat().st_size // 120
    check(n in (10_000_000, 50_000_000) and all(p.stat().st_size == 120*n for p in files),
          "expected two rank-30 files with 10M or 50M rows")
    if args.features:
        check(n == audit.N and digest(args.features) == audit.PREFIX, "wrong 50M features")
        meta, ref = audit.historical(audit.asset("input-receipt.json"), audit.asset("exact-50m.csv"))
        panel = audit.evaluation_features(args.features, meta)
    stamps, hashes = list(map(audit.identity, files)), list(map(digest, files))
    inputs = dict(rows=n, ids_sha256=hashes[0], distances_sha256=hashes[1])
    if args.features:
        inputs["recall_at_30"] = check_knn(args.features, files, ref)
        inputs["features_sha256"] = audit.PREFIX
    out = args.output.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    audit.save(out/"inputs.json", inputs)
    controls = []
    for cards in range(1, args.cards+1):
        arm, watch = out/f"gpu{cards}", out/f"monitor{cards}"
        subprocess.run([sys.executable, str(MONITOR), "--out", str(watch), "--scratch", str(arm),
                        "--cards", str(args.cards), "--timeout", "7200", "--", "Rscript", "--vanilla",
                        str(HERE/"fit.R"), str(prefix), str(arm), str(n), str(cards)], check=True,
                       env=dict(os.environ, OMP_NUM_THREADS="8", OMP_DYNAMIC="FALSE",
                                OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))
        check(list(map(audit.identity, files)) == stamps, "KNN changed during fit")
        info = json.loads((arm/"fit.json").read_text())
        counts = verify(info, n, cards)
        devices = json.loads((watch/"devices.json").read_text())
        use = json.loads((watch/"resource-audit.json").read_text())["stages"]["umap"]
        check(use["samples"] > 0 and use["peak_sampled_RSS_MiB"] > 0, "missing memory samples")
        graph = {key: digest(arm/f"xy.fuzzy.{key}.u64") for key in ("offsets", "tiles", "pairs")}
        _, start = audit.coordinates(arm/"xy.fuzzy.spectral.f32", n, [1, n])
        _, layout = audit.coordinates(arm/"xy.f32", n, [1, n])
        result = dict(graph=graph, spectral=start, layout=layout, updates=counts, packages=info["packages"])
        audit.save(arm/"audit.json", result)
        controls.append((devices, result))
    check(all(c == controls[0] for c in controls), "input build, hardware, graph, start or output differs")
    check(list(map(digest, files)) == hashes, "changed KNN content")
    summary = dict(rows=n, cards=args.cards, paired_match=True if args.cards == 2 else None)
    if args.features:
        y, stats = audit.scored_coordinates(out/"gpu1"/"xy.f32", n, meta["evaluation_rows"], ref)
        check(stats["sha256"] == layout["sha256"], "changed layout during scoring")
        summary["panel"] = audit.quality(panel, y)
        summary["full_layout"] = {k: stats["full_layout"][k] for k in
                                  ("total_hits", "total_slots", "holdout_hits", "holdout_slots")}
    audit.save(out/"verified.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cards", type=int, choices=(1, 2), default=2)
    parser.add_argument("--features", type=Path)
    main(parser.parse_args())
