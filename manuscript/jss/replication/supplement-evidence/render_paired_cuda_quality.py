"""Audit and render the historical paired CUDA quality summary."""

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
from statistics import median


PAIRS = (
    ("fastembedr_tsne", "cuml_tsne", "t-SNE / cuML t-SNE"),
    ("fastembedr_umap", "cuml_umap", "UMAP / cuML UMAP"),
    ("fastembedr_umap_binary", "cuml_umap", "UMAP (binary graph) / cuML UMAP"),
)
FIELDS = ("trustworthiness", "preserve_at_30")
EXCLUDED = ("FlowRepository_FR-FCM-ZYRM_files", "cuml_tsne")


def read_single(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f"Expected one record at {path}")
    return rows[0]


def read_fit(directory, inputs, measurement):
    dataset, method = directory.parts[-2:]
    expected_scope = "R_public_fit" if directory.parts[-3] == "r_cuda" else "direct_Python_fit"
    result = read_single(directory / "result_with_quality.csv")
    quality = read_single(directory / "quality.csv")
    receipt = read_single(directory / "status.csv")
    identity = read_single(directory / "task_identity.csv")
    if any(record["dataset"] != dataset or record["method"] != method
           for record in (result, quality, receipt, identity)):
        raise ValueError(f"Mismatched case identities at {directory}")
    sample = inputs[dataset]
    n, p, evaluated = (sample[k] for k in ("benchmark_n", "benchmark_p", "quality_n"))
    if (result["n"] != n or result["p"] != p or quality["source_n"] != n
            or result["quality_sample_n"] != evaluated or quality["quality_sample_n"] != evaluated
            or result["quality_analysis"] != "posthoc_R" or quality["analysis"] != "posthoc_R"
            or result["seed"] != "4" or result["timing_reps"] != "5"
            or result["backend"] != "cuda" or result["timing_scope"] != expected_scope):
        raise ValueError(f"Unexpected input, timing boundary or quality scope at {directory}")
    excluded = (dataset, method) == EXCLUDED
    eligible = result["timing_eligible"].lower() == "true"
    if receipt["status"] != ("invalid_fitted_kl" if excluded else "success") or eligible == excluded:
        raise ValueError(f"Unexpected terminal status or timing eligibility at {directory}")
    if excluded and (result["fitted_kl_status"] != "invalid"
                     or float(result["fitted_kl_divergence"]) != 0
                     or not 0 < float(result["sampled_kl"]) < math.inf):
        raise ValueError(f"Inconsistent fitted KL exclusion at {directory}")
    scores = tuple(float(quality[k]) for k in FIELDS)
    if (not all(0 <= x <= 1 for x in scores)
            or not all(math.isclose(value, float(result[field])) for field, value in zip(FIELDS, scores))):
        raise ValueError(f"Inconsistent post-fit quality metrics at {directory}")
    monitor_mode = "python_nomad" if method == "nomad" else directory.parts[-3]
    monitors = list((measurement / monitor_mode / dataset / method).glob("*.gpu_identity.csv"))
    if len(monitors) != 1 or not read_single(monitors[0])["gpu_uuid"].startswith("GPU-"):
        raise ValueError(f"Missing recorded CUDA device at {directory}")
    job = monitors[0].name.removesuffix(".gpu_identity.csv")
    if monitors[0].with_name(f"{job}.exit_status").read_text().strip() != "0":
        raise ValueError(f"Nonzero CUDA worker exit at {directory}")
    return scores, eligible, job, identity["job_key"]


def assemble(root):
    inputs = {p.parent.name: read_single(p) for p in sorted(root.glob("input/*/manifest.csv"))}
    if len(inputs) != 11 or any(row["full_source"].lower() != "true"
                                or row["benchmark_n"] != row["source_n"] for row in inputs.values()):
        raise ValueError("Expected all eleven archived full-source input manifests")
    outputs = root / "results/workflow_comparators"
    metric_files = sorted(outputs.glob("*/*/*/result_with_quality.csv"))
    measurement = root / "results/measurement/workflow_comparators"
    fits = {(p.parent.parent.name, p.parent.name): read_fit(p.parent, inputs, measurement)
            for p in metric_files}
    methods = {a for pair in PAIRS for a in pair[:2]} | {"nomad"}
    if len(metric_files) != 66 or set(fits) != {(d, m) for d in inputs for m in methods}:
        raise ValueError("Expected all 66 archived fit records")
    cases, rows = [], []
    for native, reference, label in PAIRS:
        paired = []
        for dataset, input_row in inputs.items():
            first, first_timed, first_job, first_dispatch = fits[dataset, native]
            second, second_timed, second_job, second_dispatch = fits[dataset, reference]
            delta_trust, delta_preserve = (a - b for a, b in zip(first, second))
            entry = dict(dataset=dataset, native=native, reference=reference,
                         fitted_rows=input_row["source_n"], sampled_rows=input_row["quality_n"],
                         trust_difference=delta_trust, preserve_difference=delta_preserve,
                         timing_eligible=first_timed and second_timed,
                         native_job=first_job, reference_job=second_job,
                         native_dispatch=first_dispatch, reference_dispatch=second_dispatch)
            paired.append(entry)
        cases.extend(paired)
        trust = median(row["trust_difference"] for row in paired)
        preserve = median(row["preserve_difference"] for row in paired)
        timed = sum(row["timing_eligible"] for row in paired)
        rows.append(f"{label} & {len(paired)} & {timed} & ${trust:+.5f} / {preserve:+.5f}$" + r" \\")
    return fits, cases, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("case_table", type=Path)
    parser.add_argument("latex_table", type=Path)
    args = parser.parse_args()
    fits, cases, rows = assemble(args.receipts)
    if Counter(timed for _, timed, *_ in fits.values()) != {True: 65, False: 1}:
        raise ValueError("The archived timing exclusion count differs")
    with args.case_table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    table = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"Pair & Quality pairs & Timing-eligible pairs & Median $\Delta$ trust / Preserve@30 \\",
             r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    args.latex_table.write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    main()
