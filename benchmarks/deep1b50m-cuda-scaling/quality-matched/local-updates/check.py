"""Audit local-step outputs and compare matched single- and multi-GPU fits."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from quality import require, store

ARMS = {"tile1": (1, 1), "tile4": (4, 4), "local4b1": (4, 1), "local4b2": (4, 2)}
NAMES = ("trustworthiness", "continuity", "preservation")


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack(directory, n):
    watch = directory / "watch"
    audit = json.loads((watch / "resource-audit.json").read_text())
    scores = json.loads((directory / "scores.json").read_text())
    require(not audit["remaining_contexts"] and audit["exit"] == 0, "unclean exit")
    require(scores["rows"] == n and scores["seed"] == 4771, "wrong panel")
    layouts = scores["layouts"]
    seeds = sorted({int(tag.split("-")[1]) for tag in layouts})
    tags = {f"{k}-{s}" for k in ARMS for s in seeds}
    require(tags and tags == set(audit["stages"]) == set(layouts), "missing arm")
    ranks = {k: {} for k in tags}
    work, boundaries, done = {}, {}, set()
    placement = None
    for line in (watch / "worker.log").read_text().splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        key, tag, *args = fields
        if key == "PLACEMENT":
            require(placement is None and tag in ("owner", "ordinal"), "bad mapping")
            placement = tag
            cards, pairs = map(int, args[:2])
            require(cards in (1, 2, 4, 8) and 0 < pairs <= n * 30, "graph dimensions")
            audit_s, upload_s = map(float, args[2:])
        elif key == "RANK":
            r, count = map(int, args[:2])
            t = list(map(float, args[2:]))
            require(placement and r not in ranks[tag] and count > 0, "rank")
            require(len(t) == 4 and all(math.isfinite(x) and x >= 0 for x in t)
                    and t[0] > 0 and t[2] > 0, "missing phase")
            require(cards == 1 or min(t) > 0, "missing collective")
            ranks[tag][r] = dict(pairs=count, edge_including_local_s=t[0],
                                 reduce_s=t[1], owner_commit_s=t[2], gather_s=t[3])
        elif key == "WORK":
            require(tag in tags and tag not in work, "duplicate work")
            work[tag] = [*map(int, args[:3]), float(args[3])]
        elif key == "BOUNDARY":
            require(tag in tags and tag not in boundaries, "duplicate boundary")
            boundaries[tag] = int(args[0])
        elif key == "OK":
            require(tag in tags and tag not in done and placement, "duplicate result")
            require(list(map(int, args[:3])) == [n, 2 * pairs, 200] and
                    float(args[3]) == layouts[tag]["optimizer_s"], "optimizer receipt")
            done.add(tag)
    require(placement and done == tags == set(boundaries) == set(work), "incomplete run")
    per_case = {}
    for tag in sorted(tags):
        arm = tag.split("-")[0]
        parts, barriers = ARMS[arm]
        steps, exchanges, payload, setup = work[tag]
        padded = ((n + cards - 1) // cards) * cards
        require(steps == 200 * parts and exchanges == 200 * barriers and
                payload == 24 * padded * (cards - 1) * exchanges, "exchange count")
        require(set(ranks[tag]) == set(range(cards)) and
                sum(x["pairs"] for x in ranks[tag].values()) == pairs, "rank coverage")
        require(0 <= boundaries[tag] <= 2 * n, "invalid boundary count")
        val = layouts[tag]
        require(val["finite_rows"] == n and val["epochs"] == 200 and
                val["directed_edges"] == 2 * pairs, "incomplete coordinates")
        require(all(math.isfinite(x) and x > 0 for x in
                    [val["optimizer_s"], setup, audit_s, upload_s]), "timing")
        for lower, upper in zip(val["minimum"], val["maximum"]):
            require(-16 <= lower < upper <= 16, "coordinate range")
        for k in ("10", "30", "100"):
            require(all(0 <= val["metrics"][k][m] <= 1 for m in NAMES), "metric")
        path = directory / (tag + ".f32")
        require(path.stat().st_size == n * 8 and digest(path) == val["sha256"],
                "coordinates changed after scoring")
        resource = audit["stages"][tag]
        if resource["samples"] > 0:
            require(len(resource["peak_per_GPU_MiB"]) >= cards, "memory coverage")
        per_case[tag] = dict(layout=val, ranks=ranks[tag], resources=resource,
            coordinate_components_at_limit=boundaries[tag], context_setup_s=setup,
            block_parts=steps, full_pair_passes=200, exchanges=exchanges, logical_send_bytes=payload)
    return dict(cards=cards, placement=placement, pairs=pairs, seeds=seeds,
                sample=scores["zero_based_rows_sha256"], cases=per_case,
                graph_and_start_audit_s=audit_s, placement_and_upload_s=upload_s)


def summarize(runs, reference=None):
    first = runs[0]
    require(reference or any(r["cards"] == 1 for r in runs), "one GPU control required")
    if reference:
        require(reference["seed"] == 4771 and
                reference["zero_based_rows_sha256"] == first["sample"],
                "one-GPU reference sample changed")
    require(len({(r["cards"], r["placement"]) for r in runs}) == len(runs),
            "duplicate card count and placement")
    for run in runs:
        require(all(run[k] == first[k] for k in ("seeds", "sample", "pairs")),
                "different evaluation or graph")
        cases = run["cases"]
        for seed in run["seeds"]:
            for key in ("tile1", "tile4"):
                name = f"{key}-{seed}"
                control = (reference["layouts"][name] if reference else
                           first["cases"][name]["layout"])
                require(control["epochs"] == 200 and control["directed_edges"] ==
                        2 * first["pairs"] and cases[name]["layout"]["sha256"] ==
                        control["sha256"],
                        f"{name} control changed across ranks or placements")
            if run["cards"] == 1:
                for key in ("local4b1", "local4b2"):
                    require(cases[f"{key}-{seed}"]["layout"]["sha256"] ==
                            cases[f"tile4-{seed}"]["layout"]["sha256"],
                            "one-card local update differs from four barriers")
        run["summary"] = {}
        for arm in ARMS:
            subset = [cases[f"{arm}-{seed}"] for seed in run["seeds"]]
            stats = dict(median_s=median(t["layout"]["optimizer_s"] for t in subset))
            for k in ("10", "30", "100"):
                stats[k] = {name: median(t["layout"]["metrics"][k][name] for t in subset)
                            for name in NAMES}
            for control in ("tile1", "tile4"):
                base = [cases[f"{control}-{s}"]["layout"] for s in run["seeds"]]
                stats[f"vs_{control}"] = dict(
                    median_paired_speedup=median(b["optimizer_s"] / t["layout"]["optimizer_s"]
                                                    for b, t in zip(base, subset)),
                    median_paired_quality_difference={k: {m: median(
                        t["layout"]["metrics"][k][m] - b["metrics"][k][m]
                        for b, t in zip(base, subset)) for m in NAMES}
                        for k in ("10", "30", "100")})
            for key in ("peak_sampled_RSS_MiB", "peak_total_GPU_MiB"):
                values = [t["resources"].get(key) for t in subset]
                stats[key] = max(values) if all(v is not None for v in values) else None
            stats["logical_send_bytes"] = subset[0]["logical_send_bytes"]
            stats["boundary_components_max"] = max(t["coordinate_components_at_limit"]
                                                    for t in subset)
            run["summary"][arm] = stats
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("n", type=int)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--csr", type=Path, help="optional directed-CSR control for seed 42")
    p.add_argument("--one-card", type=Path, help="matched one-card scores.json")
    args = p.parse_args()
    reference = json.loads(args.one_card.read_text()) if args.one_card else None
    if reference:
        require(reference["rows"] == args.n, "one-card graph size")
    runs = summarize([unpack(path, args.n) for path in args.runs], reference)
    ref = digest(args.csr) if args.csr else None
    if ref:
        require(runs[0]["cases"]["tile1-42"]["layout"]["sha256"] == ref,
                "one-update control differs from direct CSR")
    store(args.out, dict(rows=args.n, runs=runs, csr_sha256=ref,
          one_card_scores_sha256=digest(args.one_card) if args.one_card else None,
          panel="within 2,000 shared query and reference rows",
          timing="200 optimization epochs only; device setup and upload separate",
          communication="logical ring send volume across all devices, not measured traffic"))
    for r in runs:
        for name, row in r["summary"].items():
            print(r["cards"], r["placement"], name, row["median_s"],
                  row["30"]["preservation"], row["peak_sampled_RSS_MiB"],
                  row["peak_total_GPU_MiB"], row["logical_send_bytes"])


if __name__ == "__main__":
    main()
