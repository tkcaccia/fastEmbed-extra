"""Verify full finite coordinates and unchanged labels on frozen comparator rows."""

import argparse
import csv
import gzip
import hashlib
from itertools import zip_longest
import json
import math
from pathlib import Path


def read_rows(path, delimiter=","):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def read_one(path, delimiter=","):
    [row] = read_rows(path, delimiter)
    return row


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def validate_layout(layout, selection, source, selection_hash):
    if (source["full_source"].lower() != "true" or source["n"] != source["source_n"]
            or selection_hash != source["selected_rows_sha256"]):
        raise ValueError("The row and label manifest differs from the frozen full input.")
    dimensions = ("dimension_1", "dimension_2")
    identity = file_identity(layout)
    with (gzip.open(layout, "rt", newline="", encoding="utf-8") as actual,
          selection.open(newline="", encoding="utf-8") as expected):
        coordinates = csv.DictReader(actual, strict=True)
        labels = csv.DictReader(expected, strict=True)
        if (set(coordinates.fieldnames or ()) != {"benchmark_row", "source_row", "label", *dimensions}
                or len(coordinates.fieldnames) != 5
                or set(labels.fieldnames or ()) != {"row", "source_row", "label", "quality_sample"}
                or len(labels.fieldnames) != 4):
            raise ValueError("Unexpected layout or row manifest columns.")
        count = quality = labelled = 0
        for count, (observed, reference) in enumerate(zip_longest(coordinates, labels), 1):
            if observed is None or reference is None:
                raise ValueError(f"Output length differs from the input at row {count}.")
            number = str(count)
            if (None in observed or None in reference or reference["row"] != number
                    or reference["source_row"] != number
                    or observed["benchmark_row"] != number
                    or observed["source_row"] != number):
                raise ValueError(f"Invalid benchmark or source row ID at row {count}.")
            if observed["label"] is None or observed["label"] != reference["label"]:
                raise ValueError(f"Output label differs from the frozen input at row {count}.")
            try:
                finite = all(math.isfinite(float(observed[column])) for column in dimensions)
            except (ValueError, TypeError):
                finite = False
            if not finite:
                raise ValueError(f"Nonfinite or invalid coordinates at row {count}.")
            if reference["quality_sample"] not in ("TRUE", "FALSE"):
                raise ValueError(f"Invalid quality sample indicator at row {count}.")
            quality += reference["quality_sample"] == "TRUE"
            labelled += bool(reference["label"])
    if count != int(source["n"]) or quality != int(source["quality_n"]):
        raise ValueError("Full source or quality row count differs from the input manifest.")
    layout_hash = sha256(layout)
    if identity != file_identity(layout):
        raise ValueError("The finished layout changed during validation.")
    return dict(status="pass", rows=count, labelled_rows=labelled, quality_rows=quality,
                dimensions=len(dimensions), selection_sha256=selection_hash,
                layout_sha256=layout_hash)


def audit_dataset(args):
    ledger = read_rows(args.ledger)
    dataset = args.dataset
    chosen = [r for r in ledger if r["dataset"] == dataset and r["status"] == "pass"]
    if not chosen:
        raise ValueError(f"No passing timing records for {dataset}.")
    if len({(r["run"], r["slurm_job"]) for r in chosen}) != len(chosen):
        raise ValueError(f"Duplicate attempts in the ledger for {dataset}.")
    selection = args.inputs / "inputs" / dataset / "workflow_comparators/rows_labels.csv"
    selection_identity = file_identity(selection)
    selection_hash = sha256(selection)
    checked = []
    for r in chosen:
        run, method, seed = (r[k] for k in ("run", "method", "seed"))
        if any(Path(value).name != value for value in (run, dataset, method, seed)):
            raise ValueError("Invalid run, data-set, or method ID.")
        case = args.root / run / "cases" / f"{dataset}__{method}__s{seed}"
        result = (case / "results" if r["runner"] == "python" else
                  case / "workflow_comparators/r_cpu" / dataset / method)
        row = {k: r[k] for k in ("dataset", "runner", "method", "seed", "run", "slurm_job")}
        audit = dict.fromkeys(("rows", "labelled_rows", "quality_rows", "dimensions",
                              "selection_sha256", "layout_sha256"))
        try:
            binding = read_one(case / "case.tsv", "\t")
            source = read_one(case / "input.csv")
            if (any(binding[k] != r[k] for k in ("dataset", "runner", "method", "seed", "slurm_job"))
                    or (case / "terminal.tsv").read_text().split() != ["pass", "0"]
                    or (case / "exit-code").read_text().strip() != "0"
                    or read_one(result / "result.csv")["feature_sha256"] != r["feature_sha256"]
                    or source["feature_sha256"] != r["feature_sha256"]
                    or source["dataset"] != dataset):
                raise ValueError("Timing ledger identity differs from the archived case.")
            audit.update(validate_layout(result / "embedding.csv.gz", selection, source, selection_hash))
        except FileNotFoundError:
            audit.update(status="missing_receipt", error="A required layout or case receipt is absent.")
        except (OSError, EOFError, UnicodeError, csv.Error, KeyError, ValueError) as error:
            audit.update(status="invalid_layout", error=str(error))
        checked.append(dict(row, **audit))
    if selection_identity != file_identity(selection):
        raise ValueError("The frozen source labels changed during the dataset audit.")
    columns = list(dict.fromkeys(k for row in checked for k in row))
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(checked)
    failures = sum(r["status"] != "pass" for r in checked)
    print(f"{dataset}: {len(checked) - failures}/{len(checked)} full layouts passed.")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    one = modes.add_parser("one")
    batch = modes.add_parser("audit-dataset")
    for name in ("layout", "selection", "source", "output"):
        one.add_argument(name, type=Path)
    for name in ("ledger", "root", "inputs", "output"):
        batch.add_argument(name, type=Path)
    batch.add_argument("dataset")
    args = parser.parse_args()
    if args.mode == "audit-dataset":
        return audit_dataset(args)
    selection_identity = file_identity(args.selection)
    result = validate_layout(args.layout, args.selection, read_one(args.source),
                             sha256(args.selection))
    if selection_identity != file_identity(args.selection):
        raise ValueError("The frozen source labels changed during validation.")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
