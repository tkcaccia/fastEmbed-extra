"""Check the January article and supplement summaries and count grids offline."""

import array
from collections import Counter
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_grid(stem, width, bins, rows):
    root = ROOT / "densities"
    meta = json.loads((root / f"{stem}.json").read_text(encoding="utf-8"))
    size = width * bins * bins
    with gzip.open(root / f"{stem}.u{width * 8}.gz") as handle:
        raw = handle.read(size + 1)
    check(len(raw) == size and hashlib.sha256(raw).hexdigest() == meta["grid_sha256"],
          f"{stem}: incorrect grid size or hash")
    counts = array.array({4: "I", 8: "Q"}[width])
    check(counts.itemsize == width, "Unexpected native integer size")
    counts.frombytes(raw)
    if sys.byteorder != "little":
        counts.byteswap()
    check(meta["bins_per_axis"] == bins and sum(counts) == rows == meta["rows"]
          and max(counts) == meta["max_bin_count"], f"{stem}: count mismatch")
    if width == 4:
        check(meta["perplexity"] == 30 and stem == f"imagenet-k{meta['k']}",
              f"{stem}: wrong ImageNet settings")
    else:
        check(meta["points_counted"] == rows and stem == f"{meta['method']}-grid",
              f"{stem}: wrong method or total")
    return counts, meta["rendered_extent"]


def verify_sources():
    files = {"origins.csv"}
    for folder in ("summaries", "densities"):
        files.update(str(p.relative_to(ROOT).as_posix()) for p in (ROOT / folder).iterdir())
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ")
        check(name in files, f"Unexpected or duplicate file {name}")
        files.remove(name)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    check(not files, f"Unverified files {sorted(files)}")
    for method in ("tsne", "umap"):
        read_grid(method + "-grid", 8, 1024, 10**9)
    for k in (30, 90):
        read_grid(f"imagenet-k{k}", 4, 600, 1_281_167)


def summary(name, size, *keys):
    with (ROOT / "summaries" / f"{name}.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == size == len({tuple(row[k] for k in keys) for row in rows}),
          f"{name}: missing or duplicated records")
    return rows


def verify_workstations():
    rows = summary("workstations", 96, "site", "method", "rows", "backend", "storage")
    for method, fits, count in (("tsne", 117, 43), ("umap", 122, 46)):
        series = [row for row in rows if row["method"] == method]
        check(sum(int(r["fits"]) for r in series) == fits, method + " fit total")
        check(sum(bool(r["time_s"]) for r in series) == count, method + " coverage")
        for row in series:
            n = int(row["rows"])
            check(n in (10**6, 2*10**6, 5*10**6, 10**7, 2*10**7, 5*10**7), "sample size")
            check(row["backend"] in {"linux": ("cuda", "cpu"), "mac": ("metal", "cpu")}[row["site"]]
                  and row["storage"] in ("resident", "file_backed"), "workstation configuration")
            if row["status"] in ("native_ram_limit", "memory_refusal"):
                check(not row["time_s"] and row["fits"] == "0", "timed memory refusal")
                continue
            if n == 50_000_000:
                check(row["fits"] == "1", "50M extension")
            for field in ("time_s", "ram_gib", "cuda_gib"):
                if row[field]:
                    check(0 <= float(row[field + "_min"]) <= float(row[field])
                          <= float(row[field + "_max"]), "invalid range for " + field)


def verify_comparisons():
    rows = summary("cpu-comparison", 154, "dataset", "method")
    check(sum(int(r["passing_seeds"]) for r in rows) == 420, "CPU fits")
    check(Counter(r["status"] for r in rows) ==
          {"pass": 138, "single_repetition": 6, "incomplete": 10}, "CPU outcomes")
    coverage = Counter()
    for row in rows:
        method = row["method"]
        group = "pca" if method.endswith("_pca") else ("tsne" if "tsne" in method else "umap")
        check(bool(row["reported_seconds"]) == (row["status"] != "incomplete"), "CPU eligibility")
        if row["reported_seconds"]:
            check(0 < float(row["minimum_seconds"]) <= float(row["reported_seconds"])
                  <= float(row["maximum_seconds"]) <= 7200, "invalid CPU interval")
        coverage[group] += bool(row["reported_seconds"])
    check(coverage == {"pca": 33, "tsne": 49, "umap": 62}, "CPU coverage")

    rows = summary("cuda-comparison", 88, "cohort", "dataset", "method")
    check(Counter((r["cohort"], r["status"]) for r in rows) == {
        ("archive", "pass"): 43, ("archive", "invalid_fitted_kl"): 1,
        ("follow-up", "pass"): 40, ("follow-up", "cuda_device_allocation_failed"): 2,
        ("follow-up", "resident_umap_host_budget_admission"): 1,
        ("follow-up", "repeat_time_budget"): 1}, "CUDA outcomes")
    for row in rows:
        check(bool(row["seconds"]) == (row["status"] in ("pass", "repeat_time_budget")),
              "CUDA eligibility")

    rows = summary("cpu-scaling", 216, "dataset", "method", "workers")
    datasets = {r["dataset"] for r in rows}
    check(len(datasets) == 12 and sum(int(r["passing_seeds"]) for r in rows) == 644,
          "CPU scaling fits")
    expected = itertools.product(datasets, ("tsne", "umap"), (1, 2, 4, 8, 12, 16, 24, 32, 40))
    check({(r["dataset"], r["method"], int(r["workers"])) for r in rows} == set(expected),
          "CPU scaling grid")


def verify_other_tables():
    billion = summary("billion", 2, "method")
    check(len({row["panel_sha256"] for row in billion}) == 1, "different scoring panels")
    for row in billion:
        check(int(row["rows"]) == 10**9 and int(row["sampled_rows"]) == 2048, "billion counts")
        stages = ("graph_s", "init_s", "optimization_output_s")
        check(math.isclose(sum(float(row[k] or 0) for k in stages), float(row["total_s"])),
              "timing components")
    checks = summary("index-components", 4, "method")
    check(all(int(r["logical_rows"]) == 10**10 for r in checks), "index check dimensions")
    imagenet = summary("imagenet", 3, "k", "perplexity")
    check({(int(r["k"]), int(r["perplexity"])) for r in imagenet}
          == {(30, 10), (30, 30), (90, 30)}, "ImageNet settings")
    check(all(int(r["rows"]) == 1_281_167 and int(r["panel_rows"]) == 2000 for r in imagenet),
          "ImageNet denominators")
    pairs = summary("matched-width", 22, "dataset", "kwidth")
    check(len({r["dataset"] for r in pairs}) == 11 and all(
        r["kwidth"] in ("30", "90") and r["perplexity"] == "30" and r["fit_count"] == "3"
        for r in pairs), "paired comparisons")


if __name__ == "__main__":
    verify_sources()
    verify_workstations()
    verify_comparisons()
    verify_other_tables()
    print("Verified the January aggregate files, four count grids and eight summary tables.")
