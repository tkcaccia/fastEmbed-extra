"""Report only complete, source-matched three-seed support-width pairs."""

import argparse
import csv
import json
import math
import re
from pathlib import Path
import statistics
import sys


DATA = {"COIL20": (1440, 16384), "MNIST": (70000, 784), "MetRef": (873, 375)}


def read(path):
    return json.loads(path.read_text())


def case(path, expected, seed, width):
    fit = read(path)
    config = fit["config"]
    score, = fit["quality"]
    require = [
        fit["dataset"] == expected["dataset"],
        (fit["n"], fit["p"]) == (int(expected["n"]), int(expected["p"])),
        (fit["seed"], fit["width"], fit["perplexity"]) == (seed, width, 30),
        fit["input_sha256"] == expected["feature_sha256"],
        fit["quality_rows"] == int(expected["quality_n"]),
        config["backend"] == "cpu",
        config["affinity_support_k"] == width,
        config["n_iter"] == 500 and config["early_exaggeration_iter"] == 250,
        config["negative_gradient_method"] == "fft",
        math.isfinite(fit["fit_seconds"]) and fit["fit_seconds"] > 0,
        0 < fit["rss_before_fit_kib"] <= fit["rss_through_fit_kib"],
        all(0 <= score[key] <= 1 for key in ("trustworthiness", "preserve_at_30")),
    ]
    if not all(require):
        raise ValueError(f"Invalid t-SNE fit receipt: {path}")
    return {**fit, **score}


def aggregate(root, dataset, task, accounting):
    folder = root / dataset
    terminal = folder / "terminal"
    observed = next((r for r in accounting if r[1] == f"1688380_{task}"), None)
    if observed is None:
        return dict(dataset=dataset, status="pending")
    if observed[2] != "COMPLETED":
        return dict(dataset=dataset, status=observed[2].lower())
    if (not terminal.is_file() or terminal.read_text().strip() != observed[0]
            or observed[3] != "0:0" or (folder / "exit-code").read_text().strip() != "0"):
        raise ValueError(f"Fit terminal state differs from Slurm: {dataset}")
    lock = Path(__file__).with_name("source-lock.tsv")
    digest = (folder / "image.sha256").read_text().split()[0]
    identity = (folder / "ada-image-verified.tsv").read_text().strip().split("\t")
    if ((folder / "source-lock.tsv").read_bytes() != lock.read_bytes()
            or not re.fullmatch(r"[0-9a-f]{64}", digest) or identity[2] != digest
            or not re.fullmatch(r"[0-9a-f]{64}",
                                (folder / "common.sha256").read_text().split()[0])):
        raise ValueError(f"Source, image, or common input hash mismatch: {dataset}")
    with (folder / "manifest.csv").open() as stream:
        expected, = list(csv.DictReader(stream))
    prep = read(folder / "preparation.json")
    if (expected["dataset"] != dataset or expected["full_source"] != "TRUE"
            or (prep["n"], prep["p"]) != DATA[dataset] or not prep["exact"]
            or prep["backend"] != "faiss_flat_l2" or prep["neighbors"] != 90
            or prep["input_sha256"] != expected["feature_sha256"]
            or read(folder / "affinity.json")["physical_core_count"] != 4):
        raise ValueError(f"Unexpected neighbor preparation or allocation: {dataset}")
    pairs = [(case(folder / f"s{seed}-k30.json", expected, seed, 30),
              case(folder / f"s{seed}-k90.json", expected, seed, 90))
             for seed in (42, 43, 44)]
    metric = statistics.median
    summary = dict(dataset=dataset, status="complete", pairs=len(pairs))
    for key in ("fit_seconds", "rss_through_fit_kib", "trustworthiness",
                "preserve_at_30"):
        summary[f"compact_{key}"] = metric(low[key] for low, _ in pairs)
        summary[f"wider_{key}"] = metric(high[key] for _, high in pairs)
        summary[f"paired_wider_minus_compact_{key}"] = metric(
            high[key] - low[key] for low, high in pairs)
    label = "label_knn_accuracy"
    if all(fit[label] is not None for pair in pairs for fit in pair):
        if not all(0 <= fit[label] <= 1 for pair in pairs for fit in pair):
            raise ValueError(f"Invalid label accuracy: {dataset}")
        summary[f"compact_{label}"] = metric(low[label] for low, _ in pairs)
        summary[f"wider_{label}"] = metric(high[label] for _, high in pairs)
        summary[f"paired_wider_minus_compact_{label}"] = metric(
            high[label] - low[label] for low, high in pairs)
    summary["median_paired_wider_to_compact_time"] = metric(
        high["fit_seconds"] / low["fit_seconds"] for low, high in pairs)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    args = parser.parse_args()
    with (args.receipts / "accounting.tsv").open() as stream:
        accounting = list(csv.reader(stream, delimiter="|"))
    records = [aggregate(args.receipts, dataset, task, accounting)
               for task, dataset in enumerate(DATA)]
    fields = list(dict.fromkeys(key for row in records for key in row))
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
