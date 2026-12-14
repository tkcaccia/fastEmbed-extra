"""Record an Ada comparator repeat skipped after a verified long first fit."""

import importlib
import json
from pathlib import Path
import sys


report = importlib.import_module("report-ada-comparators")
root, case = map(Path, sys.argv[1:])
spec = report.read_one(case / "case.tsv", "\t")
del spec["slurm_job"]
first = report.qualifying_first_fit(root, case, spec, {})
if first is not None:
    with (case / "replication-policy.json").open("x") as stream:
        json.dump(report.replication_receipt(first), stream, indent=2)
        stream.write("\n")
