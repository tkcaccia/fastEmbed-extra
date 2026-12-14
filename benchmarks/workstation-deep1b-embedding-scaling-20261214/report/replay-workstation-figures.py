"""Replay final Figures 2 and 3 from their sealed compact evidence."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys


BENCHMARK = Path("benchmarks/workstation-deep1b-embedding-scaling-20261214/report")
EVIDENCE = "workstation-figures-2-3-final"
PLOTS = ("deep1b-tsne-scale.pdf", "deep1b-umap-scale.pdf")
MEASURED = {"measured", "single_long"}
CENSORED = {"memory_limit", "ssd_limit", "resource_limit", "native_ram_limit", "timeout"}
RUNNER_FILES = ("run.py", "plan.py", "worker.R", "embedding-neighbors.R")


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def verify_runner_source(report_dir, site, recorded):
    source = report_dir.parent / f"{site}-a1"
    expected = {name: digest(source / name) for name in RUNNER_FILES}
    need(recorded == expected, f"{site} campaign runner differs from published sources")


def renderer(report_dir):
    sys.path.insert(0, str(report_dir))
    import render_figure_2_3
    return render_figure_2_3


def load_rows(evidence):
    with (evidence / "cells.csv").open(newline="", encoding="utf-8") as stream:
        for raw in csv.DictReader(stream):
            row = {key: value for key, value in raw.items() if value != ""}
            for key in ("rows", "pending_count", "pass_count", "planned_count"):
                row[key] = int(row[key])
            for key in tuple(row):
                if (key in {"time_s", "host_gib", "cuda_gib", "mac_footprint_gib"}
                        or key.startswith(("time_s_", "host_gib_", "cuda_gib_", "mac_footprint_gib_"))):
                    row[key] = float(row[key])
            if "graph_recall_target_met" in row:
                value = row["graph_recall_target_met"]
                need(value in {"True", "False"}, "Invalid recall status")
                row["graph_recall_target_met"] = value == "True"
            yield row


def replay(report_dir, evidence, output):
    meta = json.loads((evidence / "manifest.json").read_text())
    need(meta["schema"] == "fer-jss-workstation-figures-final-v1", "Wrong figure evidence schema")
    need(set(meta["campaigns"]) == {"linux", "mac"}, "Expected both workstation source locks")
    for site, campaign in meta["campaigns"].items():
        verify_runner_source(report_dir, site, campaign["source_code_sha256"])
    need(set(meta["evidence_sha256"]) == {"cells.csv", "attempts.csv", "coverage.md"},
         "Incomplete figure evidence manifest")
    for name, checksum in meta["evidence_sha256"].items():
        need(digest(evidence / name) == checksum, f"Figure evidence changed: {name}")
    runners = {"render_figure_2_3.py", "figure_receipts.py", "plot_style.py"}
    need(set(meta["report_sha256"]) == runners, "Incomplete figure source lock")
    for name, checksum in meta["report_sha256"].items():
        need(digest(report_dir / name) == checksum, f"Figure renderer changed: {name}")
    tool = renderer(report_dir)
    cells = list(load_rows(evidence))
    need(len(cells) == 96 and all(not r["pending_count"] and r["status"] in MEASURED | CENSORED
                                  for r in cells), "Figure evidence is incomplete or ineligible")
    need(tuple(tool.render(cells, output, report_dir / "plot_style.py")) == PLOTS,
         "Both figures require audited measurements")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--companion", type=Path, default=here.parents[2])
    parser.add_argument("--evidence", type=Path, default=here / EVIDENCE)
    parser.add_argument("--output", type=Path, default=here.parent / "figures")
    args = parser.parse_args()
    replay(args.companion / BENCHMARK, args.evidence, args.output)
