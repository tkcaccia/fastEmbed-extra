"""Check the 28 December KNN summary offline using the Python standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results-knn"


def require(condition, context):
    if not condition:
        raise ValueError(f"Inconsistent KNN summary: {context}")


def check_recall(row):
    counts = [int(row[key + "_hits"]) for key in ("screen", "heldout", "independent")]
    screen, held, fresh = counts
    totals = counts + [screen + held, sum(counts)]
    scores = [hits / (30 * n) for hits, n in zip(totals, (64, 64, 1024, 128, 1152))]
    require(all(.99 < score <= 1 for score in scores), "recall threshold")
    for key, index in (("recall_at_30", 4), ("heldout_recall_at_30", 1),
                       ("independent_recall_at_30", 2)):
        require(float(row[key]) == scores[index], key)


def check_run(row, job):
    cards = job["allocation"]
    require(row["source_job"] == job["source_job"] and
            row["source_date"] == job["started_utc"][:10], "job identity")
    require((row["cohort"], row["operation"], row["status"]) ==
            ("resident-knn-20261228", "knn", "pass"), "study")
    parts = [float(row[k]) for k in ("build_copy_s", "search_merge_checks_s", "other_s")]
    t = float(row["time_s"])
    require(all(x >= 0 for x in parts) and math.isfinite(t) and
            abs(sum(parts) - t) < 1e-8, "stage total")
    if cards == 1:
        require(row["search_only_s"] == "", "single GPU search scope")
    else:
        require(0 < float(row["search_only_s"]) <= parts[1], "search subset")
    ram = float(row["peak_ram_gib"])
    total = float(row["peak_total_vram_gib"])
    peak = float(row["peak_card_vram_gib"])
    require(0 < peak <= total <= cards * peak and ram > 0, "memory peaks")
    check_recall(row)
    recall = 100 * float(row["recall_at_30"])
    heldout = 100 * float(row["heldout_recall_at_30"])
    return (f"| {cards} | {t:.3f} | {recall:.4f} | {heldout:.4f} | "
            f"{ram:.2f} | {total:.2f} | {peak:.2f} |")


def main():
    files = ("knn.csv", "provenance.json")
    expected = [f"{hashlib.sha256((RESULTS / name).read_bytes()).hexdigest()}  {name}"
                for name in files]
    require((RESULTS / "SHA256SUMS").read_text().splitlines() == expected, "hashes")
    meta = json.loads((RESULTS / "provenance.json").read_text())
    guide = (HERE / "knn-scaling.md").read_text()
    for package in ("faissR", "fastEmbedR"):
        for suffix in ("_commit", "_tree"):
            require(meta[package + suffix] in guide, package + suffix)
    worker = (HERE / "knn-scaling.R").read_text()
    reference = (HERE / "knn-reference.py").read_text()
    require(meta["input_sha256"] in worker and
            meta["input_sha256"] in (HERE / "inputs.py").read_text(), "input")
    for key in ("query_sha256", "gold_sha256"):
        require(meta[key] in worker and meta[key] in reference, key)
    with (RESULTS / "knn.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    jobs = meta["jobs"]
    require([int(row["allocation"]) for row in rows] ==
            [job["allocation"] for job in jobs] == [1, 2, 4, 8], "allocations")
    require(len({job["source_job"] for job in jobs}) == 4, "distinct jobs")
    table = [check_run(row, job) for row, job in zip(rows, jobs)]
    require(table == [line for line in guide.splitlines()
                      if line.startswith("| ") and line[2:3].isdigit()], "guide table")
    print("Verified four resident KNN results, reference hashes and guide table.")


if __name__ == "__main__":
    main()
