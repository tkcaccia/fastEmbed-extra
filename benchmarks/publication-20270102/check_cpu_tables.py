#!/usr/bin/env python3
"""Verify the printed cells, headings, dataset order and footnotes of Tables S2, S6 and S7."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
CORES = "1 2 4 8 12 16 24 32 40".split()
PANELS = (
    ("A. PCA", "fastEmbedR|irlba|scikit-learn", "fastembedr_pca irlba_pca sklearn_pca"),
    ("B. t-SNE", "fastEmbedR|FIt-SNE|Rtsne|scikit-learn|openTSNE",
     "fastembedr_tsne fitsne rtsne sklearn_tsne python_opentsne"),
    ("C. UMAP", "fastEmbedR fuzzy|fastEmbedR binary|uwot|uwot fast SGD|umap (R)|umap-learn",
     "fastembedr_umap fastembedr_umap_binary uwot uwot_fast_sgd r_umap python_umap"),
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ","))


def summary(publication, name, n, *fields):
    relative = f"summaries/{name}.csv"
    path = publication / relative
    manifest = (publication / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    check(f"{sha256(path.read_bytes()).hexdigest()}  {relative}" in manifest,
          f"Checksum mismatch for {relative}")
    rows = records(path)
    by_key = {tuple(row[k] for k in fields): row for row in rows}
    check(len(rows) == len(by_key) == n, f"{name}: wrong row count or duplicate keys")
    return by_key


def panels(replication, number, stem, count):
    # The historical TeX filenames do not follow the current table numbering.
    matches = [r["publication_artifact"] for r in records(replication / "publication-index.csv")
               if (r["document"], r["kind"], r["number"]) == ("supplement", "table", number)]
    name = f"supplement-{stem}.tex"
    check(matches == [f"replication/{name}"], f"{number}: incorrect publication index")
    source = (replication / name).read_text(encoding="utf-8")
    pattern = (r"\{\\bfseries ([^}]+)\}.*?\\begin\{tabular\}.*?\\toprule"
               r"(.*?)\\midrule(.*?)\\bottomrule\s*\\end\{tabular\}")
    tables = re.findall(pattern, source, re.S)
    check(len(tables) == source.count(r"\begin{tabular}") == count, f"{number}: panel count")
    return tables


def compare(number, table, title, header, expected):
    heading, raw_header, body = table
    context = f"{number} {title}"
    clean = re.sub(r"\\shortstack\{([^{}]+)\}", r"\1", raw_header.strip().removesuffix(r"\\"))
    columns = [v.strip().replace(r"\\", " ") for v in clean.split("&")]
    check(heading == title and columns == ["Data set", *header], f"{context}: wrong heading")
    rows = [[v.strip() for v in line.split("&")] for line in body.split(r"\\") if line.strip()]
    check([r[0] for r in rows] == list(expected), f"{context}: wrong dataset labels or order")
    for name, *values in rows:
        check(len(values) == len(header), f"{context}, {name}: column count")
        for column, got, want in zip(header, values, expected[name], strict=True):
            check(got == want, f"{context}, {name}, {column}: printed {got}, expected {want}")


def printed(row, memory=False):
    scaling = "workers" in row
    status = row["status"]
    counts = {"complete": 3, "single_repetition": 1} if scaling else {
        "pass": 3, "single_repetition": 1, "incomplete": 0}
    check(status in counts and int(row["passing_seeds"]) == counts[status],
          f"Invalid repetition count or status for {row['dataset']} {row['method']}")
    if status == "incomplete":
        check(not row["reported_seconds"], "Time limit with a reported time")
        return "Time limit"
    flags = [r"\dagger"] if status == "single_repetition" else []
    if scaling:
        native, bound = int(row["native_host_workers"]), int(row["workers"])
        check(0 < native <= bound, "Invalid worker count")
        if native < bound:
            flags.append(r"\ast")
    if memory:
        # Use the high-water mark at fit return. The worker peak also includes scoring.
        kib = int(row["reported_rss_through_call_kib"])
        check(kib <= int(row["reported_worker_peak_rss_kib"]), "Inconsistent peak RSS")
        value = kib / (1 << 20)
    else:
        value = float(row["reported_call_seconds" if scaling else "reported_seconds"])
    check(0 < value < float("inf"), "Invalid measurement")
    suffix = "$" + "{}^{" + ",".join(flags) + "}$" if flags else ""
    return format(value, ".2f" if memory else ".3f") + suffix


def verify_cpu_tables(root=ROOT):
    bench = root / "benchmarks"
    publication = bench / "publication-20270102"
    replication = root / "manuscript/jss/replication"
    rows = summary(publication, "cpu-comparison", 154, "dataset", "method")
    scaling = summary(publication, "cpu-scaling", 216, "dataset", "method", "workers")
    inputs = records(bench / "linux/ada-embedding-core-scaling-20261214/inputs.tsv")
    labels = {r["dataset"]: r["display"] for r in inputs}
    check(len(inputs) == len(labels) == len(set(labels.values())) == 12, "Scaling catalogue")
    sizes = {r["dataset"]: int(r["rows"]) for r in inputs}
    check(all(int(r["rows"]) == sizes[r["dataset"]] for r in scaling.values()), "Scaling row counts")
    catalog = records(bench / "linux/ada-table-s2-rerun-20261211/inputs/original-inputs.csv")
    check(all(int(r["rows"]) == sizes[r["dataset"]] for r in catalog), "Comparison row counts")
    order = sorted((r["dataset"] for r in catalog), key=lambda d: (sizes[d], labels[d].casefold()))
    check(len(order) == len(set(order)) == 11, "Comparison catalogue")
    for table, (title, header, methods) in zip(panels(replication, "S2", "s2", 3), PANELS, strict=True):
        expected = {labels[d]: [printed(rows[d, m]) for m in methods.split()] for d in order}
        compare("S2", table, title, header.split("|"), expected)
    for number, stem, method in (("S6", "s9", "tsne"), ("S7", "s10", "umap")):
        for i, table in enumerate(panels(replication, number, stem, 2)):
            title = ("Elapsed time (s)", "Host peak RSS (GiB)")[i]
            expected = {name: [printed(scaling[d, method, w], memory=i == 1) for w in CORES]
                        for d, name in labels.items()}
            compare(number, table, title, CORES, expected)
    print("Verified all 586 cells, headings, dataset orders and footnote marks in Tables S2, S6 and S7.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Path to the companion repository")
    args = parser.parse_args()
    try:
        verify_cpu_tables(args.root)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"CPU table verification failed: {error}\n")
