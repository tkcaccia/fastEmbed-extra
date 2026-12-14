"""Generate and validate the matched Deep1B workstation embedding plan."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import stat
import struct
import sys

GIB = 2**30
SIZES = (1, 2, 5, 10, 20, 50)
SEEDS = (42, 43, 44)
PACKAGE = {"gpuinfo": "a1122acf1cdf59c2fb2e19283353f3231d85bde3",
           "faissR": "2952e37af1003c66161347ef44d47ca186b30502",
           "fastEmbedR": "d6489386a9123960caca9f3171040eae0b594762"}
EXECUTION_HEAD = "4aaf17a2ffbc15caabd75970b015872bb337fc48"
PREFIX = {1_000_000: "ae1fcd3870e3bd244f6cc4c3d0a0ec5bbedaac76e1ad2bd1d52c2ed73a0442e6",
          10_000_000: "0cff70a2670d2b14108d9f3195a21e75f7964128d2e2cdba5127ba568e6c7334",
          50_000_000: "31f974fbc76702e06cd07fb639f313440313745ff2870d20c54d6d0a13c61890"}
PEERS = {"linux": "cuda", "mac": "metal"}
LAYOUT = {"dimensions": 2, "k": 30, "perplexity": 10, "early": 250,
          "ordinary": 500, "epochs": 200, "graph_mode": "fuzzy"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def stamp(path):
    info = path.lstat()
    require(path.is_absolute() and path.resolve(strict=True) == path and
            stat.S_ISREG(info.st_mode), f"Expected an ordinary canonical file: {path}")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_stamp(path, rows, full):
    before = stamp(path)
    with path.open("rb") as stream:
        selected, columns = struct.unpack("<ii", stream.read(8))
    require(columns == 96 and selected >= max(rows) and
            (not full or selected in (50_000_000, 100_000_000)) and
            before[2] == 8 + selected * columns * 4, "Invalid stride-ten FBIN input.")
    return {"path": str(path), "source_rows": selected, "columns": columns,
            "header_bytes": 8, "stat": before}


def features(path, rows, full=True):
    rows = sorted(set(rows))
    receipt = feature_stamp(path, rows, full)
    result, hashes, current = hashlib.sha256(), {}, 0
    with path.open("rb") as stream:
        stream.seek(receipt["header_bytes"])
        for count in rows:
            remaining = count * receipt["columns"] * 4 - current
            while remaining:
                block = stream.read(min(remaining, 8 * 1024**2))
                require(bool(block), "Short FBIN feature read.")
                result.update(block)
                remaining -= len(block)
                current += len(block)
            hashes[str(count)] = result.hexdigest()
    require(stamp(path) == receipt["stat"], "Shared input changed during prefix checks.")
    if full:
        require(all(hashes[str(count)] == expected for count, expected in PREFIX.items()),
                "The FBIN archive is not the recorded canonical stride-ten selection.")
    return {**receipt, "row_math": "original one-based row 10*r for prefix row r",
            "prefix_payload_sha256": hashes}


def budget(site, backend, route):
    if route == "resident":
        return None
    if site == "mac":
        return {"ram": 28 * GIB}
    return {"ram": 16 * GIB, **({"vram": 12 * GIB} if backend == "cuda" else {})}


def plan(site, source, smoke=False):
    sizes = (12_000,) if smoke else tuple(n * 1_000_000 for n in SIZES)
    stage = features(source, sizes, full=not smoke)
    datasets = []
    for rows in sizes:
        cells = []
        values = {**LAYOUT}
        if smoke:
            values.update(early=4, ordinary=6)
        eval_rows = sorted(random.Random(20261124).sample(range(1, rows + 1), min(2000, rows)))
        knn_rows = sorted(random.Random(9200).sample(range(1, rows + 1), min(128, rows)))
        for backend in ("cpu", PEERS[site]):
            for route in ("resident", "file_backed"):
                for method in ("tsne", "umap"):
                    cells.append({"method": method, "backend": backend, "route": route,
                                  "memory_policy": budget(site, backend, route),
                                  "workers": 8 if backend == "cpu" else 1,
                                  "id": f"{backend}-{route}-{method}"})
        datasets.append({"rows": rows, "input_payload_sha256": stage["prefix_payload_sha256"][str(rows)],
                         "exact_knn_rows": knn_rows, "quality_rows": eval_rows,
                         "graph_policy": {"builder_backend": PEERS[site], "workers": 1,
                                          "route": "file_backed", "seed": 42,
                                          "require_cagra": not smoke,
                                          "target_recall": .99,
                                          "memory_policy": budget(site, PEERS[site], "file_backed")},
                         "fit_controls": values, "cells": cells})
    return {"schema": "fer-workstation-figures-2-3-v1", "site": site, "smoke": smoke,
            "package_main": PACKAGE, "equivalent_scientific_head": EXECUTION_HEAD,
            "seeds": (42,) if smoke else SEEDS, "single_long_fit_threshold_s": 3600,
            "reference": stage, "datasets": datasets}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", choices=PEERS)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    generated = plan(args.site, args.source, args.smoke)
    if args.output == Path("-"):
        json.dump(generated, sys.stdout, sort_keys=True, indent=2, allow_nan=False)
        print()
    else:
        write_json(args.output, generated)
