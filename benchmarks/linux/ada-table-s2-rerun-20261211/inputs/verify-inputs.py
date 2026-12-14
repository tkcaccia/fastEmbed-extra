"""Verify the same eleven resident input payloads and evaluation rows used in Table S2."""

import csv
import hashlib
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


RECIPE, HISTORICAL, OUTPUT = (Path(value).resolve(strict=True) for value in sys.argv[1:])
MANIFEST = "workflow_comparators/manifest.csv"
FEATURES = "workflow_comparators/data_float32.bin"
ROWS = "workflow_comparators/rows_labels.csv"
BASIS = "matched_inputs.rds"
AFFINITY = "workflow_comparators/quality_compact_affinity.csv"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stamp(path):
    return subprocess.check_output(
        ["stat", "-Lc", "%d:%i:%s:%y:%z", str(path)],
        text=True,
        env=dict(os.environ, TZ="UTC", LC_ALL="C"),
    ).strip()


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def input_rows():
    datasets = {}
    for source in csv_rows(RECIPE / "original-inputs.csv"):
        dataset = source["dataset"]
        if dataset in datasets or not re.fullmatch(r"[A-Za-z0-9_-]+", dataset):
            raise ValueError(f"Invalid dataset identity {dataset!r}")
        datasets[dataset] = source
    if len(datasets) != 11:
        raise ValueError(f"Expected eleven historical input records, found {len(datasets)}.")
    return datasets


def historical_quality():
    by_dataset = defaultdict(set)
    for seed in csv_rows(RECIPE / "baseline-cases.csv"):
        if seed["status"] == "pass" and seed["quality_input_identity"]:
            by_dataset[seed["dataset"]].add(tuple(seed["quality_input_identity"].split()))
    return by_dataset


def verify_dataset(dataset, original, quality):
    root = HISTORICAL / "inputs" / dataset
    intake = HISTORICAL / "cases" / dataset
    if (intake / "exit-code").read_text().strip() != "0" or not (intake / "terminal").is_file():
        raise ValueError(f"The original intake did not pass for {dataset}.")
    if (intake / "manifest.csv").read_bytes() != (root / MANIFEST).read_bytes():
        raise ValueError(f"The original manifest differs for {dataset}.")
    records = csv_rows(root / MANIFEST)
    if len(records) != 1:
        raise ValueError(f"The original manifest is not a single row for {dataset}.")
    record = records[0]
    expected = {
        "dataset": dataset,
        "n": original["rows"],
        "source_n": original["rows"],
        "p": original["variables"],
        "full_source": "TRUE",
        "feature_sha256": original["ada_float32_sha256"],
        "selected_rows_sha256": original["ada_selected_rows_sha256"],
    }
    for field, value in expected.items():
        if record[field] != value:
            raise ValueError(f"{dataset}: {field} differs from the original Table S2 input.")
    if (root / FEATURES).stat().st_size != 4 * int(record["n"]) * int(record["p"]):
        raise ValueError(f"{dataset}: the float32 file extent does not match the matrix shape.")
    digests = {}
    verified = []
    for name in (BASIS, MANIFEST, FEATURES, ROWS, AFFINITY):
        locator = root / name
        before = stamp(locator)
        digests[name] = sha256(locator)
        if stamp(locator) != before:
            raise ValueError(f"{locator} changed during verification.")
        verified.append((dataset, name, digests[name], before))
    if digests[FEATURES] != record["feature_sha256"] or digests[ROWS] != record["selected_rows_sha256"]:
        raise ValueError(f"{dataset}: original feature or labelled-row digest differs.")
    if (digests[BASIS], digests[AFFINITY]) not in quality:
        raise ValueError(f"{dataset}: prepared evaluation inputs do not match a passing Table S2 seed.")
    print(f"{dataset}: {record['n']} × {record['p']}, all five files verified", flush=True)
    return verified


def main():
    expected = input_rows()
    quality = historical_quality()
    verified = []
    for dataset, original in expected.items():
        verified.extend(verify_dataset(dataset, original, quality[dataset]))
    with (OUTPUT / "input-fingerprints.tsv").open("x", encoding="utf-8") as handle:
        for row in verified:
            handle.write("\t".join(row) + "\n")


if __name__ == "__main__":
    main()
