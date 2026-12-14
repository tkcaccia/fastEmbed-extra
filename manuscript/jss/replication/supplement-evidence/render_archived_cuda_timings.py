#!/usr/bin/env python3
"""Reproduce the elapsed-time cells of the current Supplementary Table S3."""

import argparse
import csv
import math
from pathlib import Path
import re
import subprocess
import unicodedata

from render_paired_cuda_quality import read_fit, read_single


DATASETS = {
    "COIL20": "COIL-20",
    "FashionMNIST": "Fashion-MNIST",
    "flow18": "flow18",
    "FlowRepository_FR-FCM-ZYRM_files": "FlowRepository",
    "imagenet": "ImageNet",
    "Macosko2015_retina": "Macosko retina",
    "mass41": "mass41",
    "MetRef": "MetRef",
    "MNIST": "MNIST",
    "TabulaMuris": "Tabula Muris",
    "USPS": "USPS",
}
METHODS = {
    "fastembedr_tsne": "r_cuda",
    "cuml_tsne": "python_cuda",
    "fastembedr_umap": "r_cuda",
    "cuml_umap": "python_cuda",
}


def read_timings(root):
    inputs = {
        path.parent.name: read_single(path)
        for path in (root / "input").glob("*/manifest.csv")
    }
    if set(inputs) != DATASETS.keys() or any(
        row["full_source"].lower() != "true"
        or row["benchmark_n"] != row["source_n"]
        for row in inputs.values()
    ):
        raise ValueError("Expected the eleven archived full-source inputs.")
    base = root / "results"
    measurement = base / "measurement/workflow_comparators"
    rows = []
    for dataset, label in DATASETS.items():
        for method, interface in METHODS.items():
            directory = base / "workflow_comparators" / interface / dataset / method
            _, eligible, job, dispatch_job = read_fit(directory, inputs, measurement)
            result = read_single(directory / "result_with_quality.csv")
            seconds = float(result["elapsed_median_sec"])
            if not (
                math.isfinite(seconds) and seconds > 0
                and result["input_precision"] == "float32"
                and result["timing_boundary"] == "host_float32_to_host_result"
                and result["warmup_count"] == "1"
                and result["warmup_excluded"].lower() == "true"
                and result["device_synchronized"].lower() == "true"
            ):
                raise ValueError(f"Invalid fit clock at {directory}.")
            device = read_single(
                measurement / interface / dataset / method / f"{job}.gpu_identity.csv"
            )
            rows.append({
                "dataset": dataset,
                "label": label,
                "method": method,
                "timing_scope": result["timing_scope"],
                "timing_boundary": result["timing_boundary"],
                "seed": result["seed"],
                "measured_fits": result["timing_reps"],
                "excluded_warmups": result["warmup_count"],
                "fitted_rows": result["n"],
                "observed_seconds": seconds,
                "table_seconds": f"{seconds:.3f}" if eligible else "",
                "status": "pass" if eligible else "invalid_fitted_kl",
                "measurement_job": job,
                "dispatch_job": dispatch_job,
                "device_uuid": device["gpu_uuid"],
            })
    return rows


def display_rows(cases):
    cells = {
        (row["dataset"], row["method"]): row["table_seconds"] or "Invalid fitted KL"
        for row in cases
    }
    return [[label, *(cells[dataset, method] for method in METHODS)]
            for dataset, label in DATASETS.items()]


def check_pdf(path, rows):
    system_tool = Path("/usr/bin/pdftotext")
    command = str(system_tool) if system_tool.is_file() else "pdftotext"
    content = subprocess.check_output([command, "-layout", path, "-"], text=True)
    content = unicodedata.normalize("NFKC", content)
    matches = [page for page in content.split("\f") if re.search(r"^Table S3:", page, re.M)]
    if len(matches) != 1:
        raise ValueError("Expected one current elapsed-time Table S3 caption.")
    for row in rows:
        cells = (r"Invalid\s+(?:fitted\s+)?KL" if cell == "Invalid fitted KL"
                 else re.escape(cell) for cell in row)
        expected = r"^\s*" + r"\s+".join(cells) + r"\s*$"
        if not re.search(expected, matches[0], re.M):
            raise ValueError(f"Table S3 differs from the archive for {row[0]}.")
    print(f"Verified all {len(rows) * len(METHODS)} displayed timing cells against Table S3.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("case_table", type=Path)
    parser.add_argument("latex_table", type=Path)
    parser.add_argument("--check-pdf", type=Path, help="Verify the current supplement.")
    args = parser.parse_args()
    cases = read_timings(args.receipts)
    rows = display_rows(cases)
    if args.check_pdf:
        check_pdf(args.check_pdf, rows)
    with args.case_table.open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(cases[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    table = [
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"& \multicolumn{2}{c}{t-SNE} & \multicolumn{2}{c}{UMAP} \\",
        r"Data set & fastEmbedR (R call) & cuML (Python fit) "
        r"& fastEmbedR (R call) & cuML (Python fit) \\",
        r"\midrule",
        *(" & ".join(row) + r" \\" for row in rows),
        r"\bottomrule", r"\end{tabular}",
    ]
    with args.latex_table.open("x") as output:
        output.write("\n".join(table) + "\n")


if __name__ == "__main__":
    main()
