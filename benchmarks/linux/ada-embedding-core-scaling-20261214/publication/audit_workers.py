"""Check effective worker counts after the sealed Ada sweep receipts are audited."""

import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re


CORES = (1, 2, 4, 8, 12, 16, 24, 32, 40)
METHODS = ("tsne", "umap")
SEEDS = (42, 43, 44)
INPUTS_SHA = "24d5a14e47f4fc1909ecfc0d059b01003a125160b1903b751ba1429f94bd03a0"
CASES_SHA = "75f2a7b6c08c672859fc3374d409947ff0105dd491ce07e456f28e714e0ff2a6"
TERMINAL = {"pass", "failed", "timed_out", "memory_limit", "cancelled",
            "not_run_replication_policy"}


def load_rows(path, separator=",", expected_hash=None):
    if expected_hash is not None:
        require(sha256(path.read_bytes()).hexdigest() == expected_hash,
                f"Frozen manifest mismatch: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=separator))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_case_receipts(path, summary, source, cores, method, seed, allocation,
                       lock_sha, overlay_sha):
    plan_bytes = (path / "plan.json").read_bytes()
    result_bytes = (path / "result.json").read_bytes()
    plan, result = json.loads(plan_bytes), json.loads(result_bytes)
    expected_plan = {
        "dataset": source["dataset"], "method": method, "seed": seed,
        "workers": cores, "physical_cpu_count": cores,
        "rows": int(source["rows"]), "features": int(source["features"]),
        "backend": "cpu", "storage": "resident", "input": source["input"],
        "input_sha256": source["input_sha256"],
        "neighbor_manifest_sha256": source["graph_manifest_sha256"],
    }
    require(all(plan[key] == value for key, value in expected_plan.items()),
            f"Plan differs from registered dataset, binding or case: {path}")
    ids = plan["logical_cpu_ids"]
    require(isinstance(ids, list) and len(ids) >= cores
            and all(type(cpu) is int and cpu >= 0 for cpu in ids)
            and len(set(ids)) == len(ids), f"Invalid affinity IDs: {path}")
    expected_result = {
        "method": method, "seed": seed, "requested_host_workers": cores,
        "actual_optimizer": "cpu", "storage": "resident", "status": "pass",
        "knn_seconds": 0, "input_sha256": source["input_sha256"],
        "neighbor_manifest_sha256": source["graph_manifest_sha256"],
        "native_worker_scope": "native_resident_optimizer_team",
    }
    require(all(result[key] == value for key, value in expected_result.items()),
            f"Result differs from registered case or native CPU scope: {path}")
    team = result["native_host_workers"]
    require(type(team) is int and 1 <= team <= cores
            and (int(source["rows"]) <= 50_000 or team == cores),
            f"Unexpected native optimizer team {team} for {cores} cores: {path}")
    require(summary["source_lock_sha256"] == lock_sha
            and summary["runtime_overlay_sha256"] == overlay_sha
            and summary["input_sha256"] == source["input_sha256"]
            and summary["graph_manifest_sha256"] == source["graph_manifest_sha256"]
            and summary["bound_cores"] == str(cores)
            and summary["rows"] == source["rows"]
            and summary["native_host_workers"] == str(team)
            and summary["scheduler_state"] == "COMPLETED"
            and summary["scheduler_exit_code"] == "0:0"
            and int(summary["allocated_cores"]) >= allocation,
            f"Published cell differs from native or scheduler evidence: {path}")
    return {"allocated_cores": int(summary["allocated_cores"]),
            "bound_cores": cores, "effective_workers": team,
            "status": "full_team" if team == cores else "small_input_limited_team",
            "plan_sha256": sha256(plan_bytes).hexdigest(),
            "result_sha256": sha256(result_bytes).hexdigest()}


def audit(controls, run, summaries):
    inputs = load_rows(controls / "inputs.tsv", "\t", INPUTS_SHA)
    cases = load_rows(controls / "cases.tsv", "\t", CASES_SHA)
    allocation = {(row["dataset"], int(row["bound_cores"])): int(row["allocated_cpus"])
                  for row in cases}
    lock_sha = sha256((run / "source-lock.tsv").read_bytes()).hexdigest()
    overlay_sha = (run / "runtime-binding.tsv").read_text().split("\t")[0]
    require(re.fullmatch("[0-9a-f]{64}", overlay_sha), "Invalid cohort runtime SHA")
    counts = []
    for source in inputs:
        dataset = source["dataset"]
        summary = load_rows(summaries / dataset / "cells.csv")
        by_case = {(int(row["workers"]), row["method"], int(row["seed"])): row
                   for row in summary}
        expected = tuple(product(CORES, METHODS, SEEDS))
        require(len(summary) == len(by_case) == 54 and set(by_case) == set(expected),
                f"Incorrect, duplicate or incomplete summary matrix: {dataset}")
        for cores, method, seed in expected:
            row = by_case[cores, method, seed]
            name = f"core-{cores}/{method}-seed{seed}"
            require(row["dataset"] == dataset and row["case"] == name,
                    f"Unexpected case identity: {dataset}/{name}")
            cell = dict(dataset=dataset, method=method, seed=seed,
                        requested_cores=cores, status=row["status"])
            if cell["status"] == "pass":
                cell.update(read_case_receipts(
                    run / dataset / name, row, source, cores, method, seed,
                    allocation[dataset, cores], lock_sha, overlay_sha))
            else:
                require(cell["status"] in TERMINAL | {"pending"}
                        and not row["native_host_workers"],
                        f"Unverified worker count or status: {dataset}/{name}")
            counts.append(cell)
    require(len(counts) == 648, "Wrong planned cell count")
    return {"schema": "fer-ada-embedding-workers-v1",
            "source_lock_sha256": lock_sha, "runtime_overlay_sha256": overlay_sha,
            "fully_terminal": all(cell["status"] != "pending" for cell in counts),
            "cells": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controls", "run", "summaries"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--require-terminal", action="store_true")
    args = parser.parse_args()
    audit_data = audit(args.controls, args.run, args.summaries)
    require(not args.require_terminal or audit_data["fully_terminal"],
            "A scheduled case has not reached a terminal state")
    print(json.dumps(audit_data, indent=2))


if __name__ == "__main__":
    main()
