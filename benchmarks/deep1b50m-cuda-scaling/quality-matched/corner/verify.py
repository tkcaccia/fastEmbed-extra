#!/usr/bin/env python3
"""Check the published aggregate, optionally against its source receipts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sources(data, trace, report):
    checks = data["source_sha256"]
    if trace:
        require(digest(trace) == checks["cuda_trace"], "trace SHA-256")
        raw = json.loads(trace.read_bytes())
        require((raw["rows"], raw["seed"], raw["schedule"]) == (50000000, 42, 200),
                "trace settings")
        require(raw["reload_verified"] and raw["checkpoint1"]["matches_start"],
                "trace checkpoint verification")
        for i, record in enumerate(data["measured"]["checkpoints"], 1):
            original = raw[f"checkpoint{i}"]
            require(all(original[k] == v for k, v in record.items()), "trace values")
    if report:
        require(digest(report) == checks["host_report"], "host report SHA-256")
        raw = json.loads(report.read_bytes())
        require(raw["global_spectral_sha256_from_receipt"] == data["measured"]["spectral_sha256"],
                "host input")
        require(raw["distinct_start_positions"] == data["group"]["rows"], "group size")
        for key in ("directed_unit_weight_edges", "directed_external_edges", "degree_histogram"):
            require(raw["graph"][key] == data["group"][key], "graph values")
        for name, key in (("device_power_approximation", "first_active_host_replay"),
                          ("ordinary_power", "ordinary_power_replay")):
            source = raw["seeds"]["42"][key]
            for k, v in data["modeled"][name].items():
                if isinstance(v, dict):
                    require(all(source[k][q] == x for q, x in v.items()), k)
                else:
                    require(source[k] == v, k)


def paired_scores(rows):
    """Check the denominators and report the two pairs in Supplementary Section 2.3."""
    for seed in ("42", "45"):
        pair = {r["method"]: r for r in rows if r["seed"] == seed}
        for method in ("UMAP coordinated", "UMAP inplace"):
            r = pair[method]
            scores = []
            for name in ("primary_2000", "replication_2000"):
                t, c, p = (float(r[f"{name}_{metric}_at30"]) for metric in
                           ("trustworthiness", "continuity", "preservation"))
                require(all(0 <= x <= 1 for x in (t, c, p)), "invalid panel score")
                links = p * 2000 * 30
                require(abs(links - round(links)) < 1e-7, "invalid panel hit count")
                scores.append(f"{t:.3f}/{c:.3f}/{p:.2%}")
            hits = int(r["exact1024_retained"])
            require(0 <= hits <= 1024 * 30, "invalid full-layout hit count")
            print(f"{seed} {method}: {scores[0]}, {scores[1]}, {hits}/30720")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, help="Original CUDA trace receipt, if available")
    parser.add_argument("--report", type=Path, help="Original host replay report, if available")
    args = parser.parse_args()
    remaining = {"diagnostic.json", "README.md", "verify.py", "paired-fits.csv"}
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        require(name in remaining, "unexpected or repeated manifest entry")
        require(digest(HERE / name) == expected, f"SHA-256 mismatch for {name}")
        remaining.remove(name)
    require(not remaining, "missing manifest entry")
    d = json.loads((HERE / "diagnostic.json").read_bytes())
    m, g, model = d["measured"], d["group"], d["modeled"]
    first, second = m["checkpoints"]
    require((d["rows"], d["seed"], d["settings"]["scheduled_epochs"]) ==
            (50_000_000, 42, 200), "trace scope")
    require(all(re.fullmatch("[0-9a-f]{40}", value) for value in d["commits"].values()),
            "source revisions")
    hashes = [*d["source_sha256"].values(), first["hash"], second["hash"]]
    require(all(re.fullmatch("[0-9a-f]{64}", value) for value in hashes), "source hashes")
    n = g["rows"]
    with (HERE / "paired-fits.csv").open(encoding="utf-8", newline="") as f:
        fits = list(csv.DictReader(f))
    require(len(fits) == len({r["layout_sha256"] for r in fits}) == 4, "four matched layouts")
    for method, expected_positions in (("UMAP coordinated", 1), ("UMAP inplace", n)):
        pair = [r for r in fits if r["method"] == method]
        require({r["seed"] for r in pair} == {"42", "45"}, "paired seeds")
        for r in pair:
            require(int(r["rows"]) == d["rows"] and int(r["exact1024_slots"]) == 1024 * 30
                    and all(d["commits"][p].startswith(r[p]) for p in d["commits"]),
                    "row count, search panel or revision")
            require(int(r["distinct_coordinates_in_previous_42"]) == expected_positions
                    and int(r["corner_rows"]) == (n if expected_positions == 1 else 0),
                    "end-of-fit positions")
            require(int(r["edge_visits"]) == first["edge_visits"] * d["settings"]["scheduled_epochs"],
                    "incomplete schedule")
    degree = g["degree_histogram"]
    require(n == sum(degree.values()) == 42 and g["directed_external_edges"] == 0,
            "group membership")
    edges = sum(int(k) * v for k, v in degree.items())
    require(edges == g["directed_unit_weight_edges"] == 1590, "directed degree sum")
    require(first["epoch"] == 1 and first["hash"] == m["spectral_sha256"]
            and first["distinct_group_pairs"] == n and first["at_corner"] == 0,
            "first checkpoint")
    require(second["epoch"] == 2 and second["hash"] != first["hash"]
            and second["distinct_group_pairs"] == 1 and second["at_corner"] == n
            and m["checkpoint_2_reload_verified"], "second checkpoint")
    require(first["edge_visits"] == 2591816408 and
            second["edge_visits"] == 2 * first["edge_visits"], "logical edge visits")
    bound = d["settings"]["coordinate_limit"]
    require(second["x_range"] == [-bound] * 2 and second["y_range"] == [bound] * 2,
            "observed corner")
    require(model["first_active_index"] + 1 == second["epoch"], "schedule")
    for key in ("device_power_approximation", "ordinary_power"):
        step = model[key]
        require(step["negative_draws"] == step["negative_updates"] == 4 * edges,
                "first active negative draws")
        x, y = step["unclamped_xy_range"]
        margins = [-bound - max(x), min(y) - bound]
        require(min(margins) > 0 and all(math.isclose(a, b) for a, b in
                zip(margins, step["minimum_overshoot_xy"])), "pre-clamp margins")
        require(step["predicted_corner_xy"] == [-bound, bound]
                and step["predicted_corner_rows"] == second["at_corner"],
                "predicted corner")
        require(step["attraction"]["signed_sum_xy"] == [0, 0], "internal force balance")
        for force in ("attraction", "repulsion"):
            stats = step[force]
            require(math.hypot(*stats["signed_sum_xy"]) <= stats["sum_row_norms"],
                    "vector norm bound")
    check_sources(d, args.trace, args.report)
    paired_scores(fits)
    print("PASS. The first layout matches the start. All 42 tracked rows share "
          "the predicted corner in the second layout.")
    if args.trace or args.report:
        print("Supplied source receipts match the published values.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError) as exc:
        sys.exit(f"FAIL. {exc}")
