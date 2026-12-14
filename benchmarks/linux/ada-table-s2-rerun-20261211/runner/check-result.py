"""Check the measurement, fit identity, and full output before retaining compact receipts."""

import json
import math
from importlib import import_module
from pathlib import Path
import sys


def main():
    local, result, selection = map(Path, sys.argv[1:])
    reporter = import_module("report-ada-comparators")
    validator = import_module("validate-comparator-layout")
    case = reporter.read_one(local / "case.tsv", "\t")
    source = reporter.read_one(local / "input.csv")
    fit = reporter.read_one(result / "result.csv")
    status = reporter.read_one(result / "status.csv")
    fit_clock = json.loads((local / "fit-budget.json").read_text())
    seconds = float(fit["elapsed_median_sec"])
    scope = {"direct_Python_fit"} if case["runner"] == "python" else {
        "R_public_fit", "R_workflow_fit"
    }
    if not (
        status["status"] == "success"
        and all(fit[key] == case[key] for key in ("dataset", "method", "seed"))
        and all(fit[key] == source[key] for key in ("feature_sha256", "n", "p"))
        and fit["backend"] == "cpu"
        and fit["actual_backend"] in {"cpu", "cpu_covariance", "cpu_rsvd"}
        and fit["timing_eligible"].lower() == "true"
        and fit["timing_policy"] == "one_fit_per_process"
        and fit["timing_reps"] == "1"
        and fit["timing_scope"] in scope
        and fit_clock["status"] == "finished"
        and 0 < seconds <= 7200
        and math.isclose(seconds, fit_clock["measured_fit_seconds"], abs_tol=0.001)
    ):
        raise ValueError("Fit receipt disagrees with the frozen case or measured fit clock.")
    with (local / "data.sha256").open() as handle:
        labels_digest = next(
            line.split()[0] for line in handle if line.split()[1] == "rows_labels.csv"
        )
    if validator.sha256(selection) != labels_digest:
        raise ValueError("Labels changed since input admission.")
    audit = validator.validate_layout(result / "embedding.csv.gz", selection, source, labels_digest)
    (local / "layout-audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
