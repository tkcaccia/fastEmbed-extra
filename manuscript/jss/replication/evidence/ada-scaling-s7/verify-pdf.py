"""Cross-check the source-locked Ada fit receipts against Supplementary Table S7."""

from collections import Counter
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import re
import sys
from subprocess import check_output
from unicodedata import normalize


DATASETS = {
    "COIL20": "COIL20", "MNIST": "MNIST", "flow18": "flow18", "ImageNet": "imagenet",
    "Deep1B 10M": "deep1b10m", "USPS": "USPS", "Fashion-MNIST": "FashionMNIST",
    "MetRef": "MetRef", "Macosko retina": "Macosko2015_retina",
    "Tabula Muris": "TabulaMuris", "mass41": "mass41",
}
BASE_DATASETS = {"COIL20", "MNIST", "flow18", "imagenet", "deep1b10m"}
CORES = (1, 2, 4, 8, 12, 16, 24, 32, 40)
METHODS = {"t-SNE": "tsne", "UMAP": "umap"}
CAMPAIGNS = {
    "core-sweep-main-0e04cca-a1": (
        "eb7d4ea3039bf1f5126b5bb987a68041091f2762a879d457371767681de437f0",
        "016395d33106b2f34b10b5cd1f400b246d141f007f97c30312b02e5b8b133819",
    ),
    "ada-scaling-extension-e4c56cd-a1": (
        "d66b15d7f190d79b66233e8d8a2164c6c40ada9e06e78bffe6794a6614109444",
        "12db9915682ed4eecf0ce22f270c4b9358e22a8559648019e8c3b7bf18d33f44",
    ),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_table(work):
    cells = {}
    summary = {}
    for dataset in DATASETS.values():
        campaign = (
            "core-sweep-main-0e04cca-a1" if dataset in BASE_DATASETS
            else "ada-scaling-extension-e4c56cd-a1"
        )
        source_sha, image_sha = CAMPAIGNS[campaign]
        with (work / "summary" / dataset / "cells.csv").open(newline="") as stream:
            for row in DictReader(stream):
                if row["status"] != "pass":
                    continue
                receipt = work / campaign / dataset / row["case"]
                graph = receipt / "graph"
                graph_sources = {
                    name: value
                    for value, name in (
                        line.split() for line in (graph / "SHA256SUMS").read_text().splitlines()
                    )
                }
                audit = json.loads((graph / "knn-audit.json").read_text())
                fit = json.loads((receipt / "result.json").read_text())
                if not (
                    digest(receipt / "source-lock.tsv") == digest(graph / "source-lock.tsv") == source_sha
                    and graph_sources["source-lock.tsv"] == source_sha
                    and digest(graph / "knn-audit.json") == graph_sources["knn-audit.json"]
                    and digest(graph / "SHA256SUMS") == row["graph_manifest_sha256"]
                    and row["image_sha256"] == image_sha
                    and (receipt / "ada-image-verified.tsv").read_text().split()[-1] == image_sha
                    and audit["status"] == "pass"
                    and audit["input_sha256"] == row["input_sha256"]
                    and audit["mean_recall"] == fit["measured_input_graph_recall"]
                ):
                    raise ValueError(f"Source, image, or audited graph differs for {receipt}")
                cells[(dataset, row["method"], int(row["workers"]), row["seed"])] = row
        with (work / "summary" / dataset / "medians.csv").open(newline="") as stream:
            for row in DictReader(stream):
                summary[(dataset, row["method"], int(row["workers"]))] = row
    if len(cells) != 588:
        raise ValueError(f"Expected 588 passing fits, found {len(cells)}")
    return cells, summary



def read_flowrepository():
    here = Path(__file__).resolve().parent
    evidence = json.loads((here / "flowrepository-evidence.json").read_text())
    fit_path = here / "flowrepository-medians.csv"
    if (evidence["status"] != "verified_original_campaign"
            or evidence["passed"] != 54
            or evidence["timed_out"] or evidence["one_hour_repetition_skips"]
            or digest(fit_path) != evidence["published_medians_sha256"]):
        raise ValueError("Unexpected FlowRepository source or disposition")
    with fit_path.open(newline="") as stream:
        published = list(DictReader(stream))

    fits, groups = {}, {}
    for row in evidence["cases"]:
        key = (row["method"], row["cores"])
        group = groups.setdefault(key, {})
        if row["seed"] in group or row["bound_cores"] != row["cores"]:
            raise ValueError(f"Unexpected FlowRepository seed or affinity in {key}")
        group[row["seed"]] = row
    if len(groups) != 18 or len(published) != 18:
        raise ValueError("Expected all eighteen FlowRepository fit groups")
    for row in published:
        key = (row["method"], int(row["bound_cores"]))
        group = groups[key]
        if (set(group) != {42, 43, 44} or int(row["completed_seeds"]) != len(group)
                or float(row["time_seconds"]) != median(v["time_seconds"] for v in group.values())
                or int(row["peak_rss_through_call_kib"]) != median(
                    v["peak_rss_through_call_kib"] for v in group.values()
                ) or {v["native_workers"] for v in group.values()} != {int(row["native_workers"])}):
            raise ValueError(f"FlowRepository medians do not match the three seeds in {key}")
        fits[("FlowRepository", *key)] = {
            "status": "complete",
            "median_call_seconds": row["time_seconds"],
            "median_rss_through_call_kib": row["peak_rss_through_call_kib"],
            "native_host_workers": row["native_workers"],
        }
    return fits

def verify_pdf(work, path):
    cells, summary = read_table(work)
    text = check_output(["pdftotext", "-layout", path, "-"], text=True)
    pages = [
        normalize("NFKC", page).replace("∗", "*") for page in text.split("\f")
        if "Table S7: Resident t-SNE and UMAP scaling with supplied neighbors" in page
    ]
    if len(pages) != 1:
        raise ValueError("Expected exactly one Table S7")
    historical = "FlowRepository Both In progress" in " ".join(pages[0].split())
    expected_groups = 195 if historical else 213
    expected_values = 396 if historical else 432
    if not historical:
        summary.update(read_flowrepository())
    labels = {**DATASETS, "FlowRepository": "FlowRepository"}
    panel = "time"
    dataset = ""
    seen = set()
    groups = Counter()
    for line in pages[0].splitlines():
        if "Host RSS high-water mark at return (GiB)" in line:
            panel = "rss"
        match = re.fullmatch(r"\s*(.*?)\s*(t-SNE|UMAP)\s+([0-9].*)", line)
        if not match:
            continue
        label, title, values = match.groups()
        if label.strip():
            dataset = labels[label.strip()]
        method = METHODS[title]
        printed = re.sub(r"\s+\*$", "*", values.strip()).split()
        if len(printed) != len(CORES):
            raise ValueError(f"Unexpected {panel} column count for {dataset} {method}")
        field = "call_seconds" if panel == "time" else "rss_through_call_kib"
        for cores, observed in zip(CORES, printed):
            identity = dataset, method, cores
            row = summary[identity]
            status = row["status"]
            single = status == "single_repetition"
            if single:
                row = cells[(*identity, "42")]
            value = float(row[field if single else "median_" + field])
            expected = f"{value:.3f}" if panel == "time" else f"{value / 2**20:.2f}"
            if single:
                expected += "†"
            if int(row["native_host_workers"]) < cores:
                expected += "*"
            if expected != observed or (panel, *identity) in seen:
                raise ValueError(f"{panel} {identity}: expected {expected}, found {observed}")
            seen.add((panel, *identity))
            if panel == "time":
                groups[status] += 1
    if len(seen) != expected_values or groups != {
            "complete": expected_groups, "single_repetition": 3}:
        raise ValueError(f"Unexpected Table S7 coverage: {len(seen)} fields, {groups}")
    print(f"Table S7 verified: {len(seen)} timing and RSS values, {expected_groups} "
          "three-seed medians and three single fits.")


if __name__ == "__main__":
    verify_pdf(Path(sys.argv[1]), Path(sys.argv[2]))
