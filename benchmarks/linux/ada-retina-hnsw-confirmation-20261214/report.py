"""Recompute the manuscript's paired Retina results from 18 audited fits."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
from statistics import median


METHODS = {"fastembedr_tsne": "t-SNE", "fastembedr_umap": "Fuzzy UMAP",
           "fastembedr_umap_binary": "Binary UMAP"}
SEEDS = [42, 43, 44]
METRICS = ("trustworthiness", "preserve_at_30")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)

def seconds(value):
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def summarize(record):
    require(record["rows"] == 44808 and record["features"] == 50
            and record["physical_cores"] == 4 and record["rank"] == 30
            and record["quality_panel_size"] == 2000
            and record["independent_reference_queries"] == 512
            and record["selected_recall"] == 0.99
            and record["cases"].keys() == METHODS.keys(), "Unexpected benchmark scope.")
    print("| Method | Stock fit (s) | Revised fit (s) | KNN speedup | Minimum revised recall |")
    print("| --- | ---: | ---: | ---: | ---: |")
    placement = set()
    quality_changes = []
    for key, label in METHODS.items():
        arms = record["cases"][key]
        require(arms.keys() == {"stock", "candidate"}, "Incomplete matched comparison.")
        stock, revised = arms["stock"], arms["candidate"]
        for arm, cases in arms.items():
            require([row["seed"] for row in cases] == SEEDS, "Expected the exact three seeds.")
            for row in cases:
                placement.add((row["step"], *row["physical_cores"]))
                require(row["step"].split(".")[0] == str(record["slurm_job_id"])
                        and len(set(row["physical_cores"])) == 4
                        and 0 < row["knn_seconds"] <= row["public_seconds"] <= 180
                        and len(row["independent_recall_halves"]) == 2
                        and all(0.99 <= value <= 1 for value in row["independent_recall_halves"])
                        and all(0 <= row["scores"][metric] <= 1 for metric in METRICS)
                        and row["hnsw"]["backend_used"] == "faiss_hnsw"
                        and row["hnsw"]["target_recall"] == 0.99,
                        "Bad fit, placement or quality audit.")
                if arm == "candidate":
                    require(row["hnsw"]["pilot_recall"] >= row["hnsw"]["pilot_guard_recall"]
                            and row["hnsw"]["recall_status"] == "pilot_exact_reference_passed",
                            "Revised fit failed the original pilot guard.")
        require(all(a["schedule"] == b["schedule"] for a, b in zip(stock, revised)),
                "A paired fit changed the schedule.")
        durations = [median(row["public_seconds"] for row in arm) for arm in (stock, revised)]
        speedup = (median(row["knn_seconds"] for row in stock)
                   / median(row["knn_seconds"] for row in revised))
        minimum = min(recall for row in revised for recall in row["independent_recall_halves"])
        differences = [median(b["scores"][metric] - a["scores"][metric]
                              for a, b in zip(stock, revised)) for metric in METRICS]
        quality_changes.extend(differences)
        saved = record["methods"][key]
        require(durations == [saved["median_call_seconds"][arm] for arm in ("stock", "candidate")]
                and math.isclose(speedup, saved["knn_speedup"])
                and minimum == saved["candidate_min_independent_half_recall"]
                and differences == [saved["paired_median_quality_changes"][m] for m in METRICS],
                "Compact result and its retained fit receipts differ.")
        require(speedup >= 1.20 and durations[1] < durations[0]
                and all(abs(delta) <= 0.01 for delta in differences),
                "A method missed the speed or quality screen.")
        print(f"| {label} | {seconds(durations[0])} | {seconds(durations[1])} "
              f"| {speedup:.2f}× | {minimum:.4f} |")
    require(len(placement) == 1, "The fits must share one Slurm step and four physical cores.")
    print(f"\nLargest absolute paired median quality difference {max(map(abs, quality_changes)):.4f}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", nargs="?", type=Path,
                        default=Path(__file__).with_name("fit-audit.json"))
    args = parser.parse_args()
    summarize(json.loads(args.receipt.read_text()))
