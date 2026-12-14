#!/usr/bin/env python3
"""Extract the frozen Table S2 selected fits and their matching metadata."""
import argparse
import importlib.util
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("companion", type=Path)
parser.add_argument("verified", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()

root = args.companion
loader = importlib.util.spec_from_file_location(
    "report", root / "benchmarks/linux/jss-memory-aware-20261124/report-ada-comparators.py"
)
report = importlib.util.module_from_spec(loader)
loader.loader.exec_module(report)
runs = root / "provenance/runs"
plan_dir = runs / "20261125-jss-ada-comparator-figures-a8"
final_dir = runs / "20261126-jss-ada-cpu-terminal-a46"
plan = {
    report.grouping_key(row): row for row in report.rows(plan_dir / "plan.tsv", "\t")
}
attempts = report.load_validated_attempts(args.verified / "validated-attempts.csv", plan)
corrected = report.include_corrected_attempts(
    runs / "20261125-jss-ada-comparator-corrected-retina-a15/corrected-attempts.csv",
    plan, attempts, 7200,
)
accounting = args.verified / "slurm.tsv"
capped = report.include_capped_retries(
    [args.verified / name for name in ("comparator-fits-2h-a1", "comparator-fits-2h-a2")],
    plan, attempts, {}, accounting, 7200, 64000,
)
report.classify_failures(attempts, accounting, capped, True)
python_run = "comparator-fits-a2"
skips = report.read_repetition_dispositions(
    plan_dir / "scheduler-repetition-policy.txt", plan, attempts, python_run,
)
for batch in attempts.values():
    for fit in batch:
        if fit["status"] in report.PASSING and fit["seconds"] > 7200:
            fit["status"] = report.FIT_BUDGET_EXCEEDED
seeds, groups = report.aggregate(plan, attempts, python_run, True, skips, True, corrected, capped, True)
archived = report.rows(final_dir / "completion-audit.csv")
assert len(seeds) == len(archived) == 462
args.output.mkdir(parents=True, exist_ok=False)
export = []
for row, receipt in zip(seeds, archived, strict=True):
    key = report.grouping_key(row)
    assert key == report.grouping_key(receipt)
    assert all(str(row[field] if row[field] is not None else "") == receipt[field] for field in (
        "status", "slurm_job", "selected_run", "policy_skipped_job",
    )), key
    if row["seconds"] is not None:
        assert row["seconds"] == float(receipt["seconds"]), key
    selected = next((
        fit for fit in attempts.get(key, ())
        if fit["slurm_job"] == row["slurm_job"] and fit["run"] == row["selected_run"]
    ), {})
    export.append({
        **receipt, **{field: selected.get(field) for field in report.COMPACT_FIELDS
                      if field not in receipt},
    })
report.write_csv(args.output / "baseline-cases.csv", export)
report.write_csv(args.output / "baseline-method-cells.csv", groups)
assert (args.output / "baseline-method-cells.csv").read_bytes() == (
    final_dir / "method-cells.csv"
).read_bytes()
print(f"Verified {len(export)} seed cases and {len(groups)} groups against the published ledger.")
