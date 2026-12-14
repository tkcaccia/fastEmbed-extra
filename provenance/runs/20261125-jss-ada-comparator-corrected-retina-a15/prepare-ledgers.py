"""Preserve two interrupted jobs and admit the separately audited retina cohort."""

import csv
import importlib
from pathlib import Path
import sys


run = Path(__file__).resolve().parent
sys.path.insert(0, str(run.parents[2] / "benchmarks/linux/jss-memory-aware-20261124"))
report = importlib.import_module("report-ada-comparators")
raw, output = map(Path, sys.argv[1:])
previous = run.parent / "20261125-jss-ada-comparator-two-hour-a14"
older = run.parent / "20261125-jss-ada-comparator-figures-a8"
retina = run.parent / "20261125-jss-ada-retina-comparator-verified-a1"
planned = {report.grouping_key(row): row for row in report.rows(older / "plan.tsv", "\t")}
legacy = report.rows(previous / "validated-attempts.csv")
slurm = report.rows(run / "scheduler.tsv", "|")

interrupted = {
    "1671664_256": ("comparator-fits-a1", "imagenet__fitsne__s42"),
    "1673234_375": ("comparator-fits-a2", "mass41__sklearn_tsne__s44"),
}
for job, (root_name, case_name) in interrupted.items():
    root = raw / root_name
    path = root / "cases" / case_name
    job_case = report.read_one(path / "case.tsv", "\t")
    key = report.grouping_key(job_case)
    fit = report.read_attempt(root, path, planned[key], {})
    allocation, = (row for row in slurm if row["JobID"] == job)
    if ((allocation["State"], allocation["ExitCode"], allocation["ReqMem"]) !=
            ("FAILED", "0:9", "62.50G") or fit["slurm_job"] != allocation["JobIDRaw"]
            or fit["status"] != "running_or_incomplete"
            or any(row["slurm_job"] == fit["slurm_job"] for row in legacy)):
        raise ValueError(f"Incomplete or mismatched failed case for {job}")
    report.classify_failures({key: [fit]}, run / "scheduler.tsv")
    if (fit["status"], fit["failure_reason"]) != ("failed", "other"):
        raise ValueError(f"The cause of signal 9 remains unconfirmed for {job}")
    legacy.append({field: fit[field] for field in report.COMPACT_FIELDS})

image = (retina / "image.sha256").read_text().split()[0]
corrected = report.rows(retina / "attempts.csv")
fit_jobs = {row["slurm_job"] for row in corrected}
successful = {row["JobIDRaw"] for row in slurm if row["JobID"].startswith("1673670_")
              and (row["State"], row["ExitCode"], row["ReqMem"]) == ("COMPLETED", "0:0", "62.50G")}
if len(fit_jobs) != 9 or fit_jobs != successful or {row["image_sha256"] for row in corrected} != {image}:
    raise ValueError("Missing common image or 62.50 GiB resource proof for retina")

output.mkdir()
report.write_csv(output / "validated-attempts.csv", legacy)
report.write_csv(output / "corrected-attempts.csv", [
    {field: row[field] for field in report.COMPACT_FIELDS} for row in corrected
])
history = report.rows(previous / "classification-slurm.tsv", "|")
known = {row["JobIDRaw"] for row in history}
failed_allocations = {row["JobIDRaw"] for row in slurm if row["JobID"] in interrupted}
with (output / "classification-slurm.tsv").open("x", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(history[0]), delimiter="|",
                            lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(history)
    writer.writerows(row for row in slurm if row["JobIDRaw"].split(".", 1)[0] in failed_allocations
                     and row["JobIDRaw"] not in known)
