"""Audit and summarize resident Ada t-SNE and UMAP core sweeps."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
from statistics import median

from ada_accounting import accounting_rows, case_tasks, read_submissions


WORKERS = (1, 2, 4, 8, 12, 16, 24, 32, 40)
SEEDS = (42, 43, 44)
METHODS = ("tsne", "umap")


def check_allocation(path, dataset, workers, accounting_cpus):
    requested = workers
    if dataset == "deep1b10m":
        requested = 40
    elif dataset == "FlowRepository_FR-FCM-ZYRM_files":
        requested = max(8, workers)
    job_receipt = path / "slurm.txt"
    # Some compact legacy exports retain only the sacct request count.
    if not job_receipt.is_file():
        if accounting_cpus != requested:
            raise ValueError(f"Unexpected scheduler CPU request for {path}")
        return None
    scheduler = job_receipt.read_text()
    request = re.search(r"\bCPUs/Task=(\d+)\b", scheduler)
    allocation = re.search(r"\bNumCPUs=(\d+)\b", scheduler)
    if (request is None or allocation is None or int(request[1]) != requested or
            int(allocation[1]) < requested or
            accounting_cpus not in (requested, int(allocation[1]))):
        raise ValueError(f"Unexpected scheduler CPU allocation for {path}")
    # Earlier sacct exports kept ReqCPUS. NumCPUs records the allocation.
    return int(allocation[1])


def read_runtime_identity(path):
    source_lock = (path / "source-lock.tsv").read_bytes()
    expected = ("gpuinfo", "faissR", "fastEmbedR")
    pins = source_lock.decode("ascii").splitlines()
    binding = (path / "runtime-binding.tsv").read_text().strip().split("\t")
    if (len(pins) != len(expected) or
            any(not re.fullmatch(f"{name}\t[0-9a-f]{{40}}", pin)
                for name, pin in zip(expected, pins)) or
            len(binding) != 2 or not re.fullmatch("[0-9a-f]{64}", binding[0]) or
            not binding[1]):
        raise ValueError(f"Invalid source or runtime binding in {path}")
    return dict(source_lock_sha256=hashlib.sha256(source_lock).hexdigest(),
                runtime_overlay_sha256=binding[0])


def read_case(root, jobs, dataset, workers, method, seed, runtime_identity,
              *, call_rss=False, native_workers=False, scheduler=None):
    name = f"core-{workers}/{method}-seed{seed}"
    path = root / name
    row = dict(dataset=dataset, workers=workers, method=method, seed=seed, case=name,
               status="pending", job=None, scheduler_state=None, scheduler_exit_code=None,
               allocated_cores=None, bound_cores=None,
               cpu_model=None, input_sha256=None, image_sha256=None,
               source_lock_sha256=None, runtime_overlay_sha256=None,
               graph_manifest_sha256=None, rows=None, call_seconds=None, worker_peak_rss_kib=None,
               trustworthiness_at_30=None, preservation_at_30=None)
    if call_rss:
        row["rss_through_call_kib"] = None
    if native_workers:
        row["native_host_workers"] = None
    if scheduler:
        row.update(job=scheduler["job"], scheduler_state=scheduler["state"],
                   scheduler_exit_code=scheduler["exit_code"])
        state = scheduler["state"].split()[0]
        if state in ("TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "FAILED",
                     "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED", "REVOKED"):
            row["status"] = {"TIMEOUT": "timed_out", "OUT_OF_MEMORY": "memory_limit",
                             "CANCELLED": "cancelled"}.get(state, "failed")
            return row
        if state in ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED"):
            return row
    marker = path / "embedding.terminal"
    if not marker.is_file():
        policy = path / "replication-policy.json"
        if policy.is_file():
            skipped = json.loads(policy.read_text())
            first = root / f"core-{workers}" / f"{method}-seed42"
            fit = json.loads((first / "result.json").read_text())
            if (seed == 42 or skipped["baseline_case"] != first.name
                    or skipped["status"] != "not_run_replication_policy"
                    or skipped["worker_started"] is not False
                    or skipped["cutoff_seconds"] != 3600 or fit["status"] != "pass"
                    or not (first / "embedding.terminal").is_file()
                    or read_runtime_identity(first) != runtime_identity
                    or not math.isfinite(fit["full_embedding_seconds"])
                    or fit["full_embedding_seconds"] != skipped["baseline_call_seconds"]
                    or not skipped["baseline_call_seconds"] > 3600
                    or (path / "result.json").exists()
                    or (path / "exit-code").read_text().strip() != "0"):
                raise ValueError(f"Invalid one-repetition disposition for {name}")
            row["status"] = skipped["status"]
            return row
        if (path / "exit-code").is_file() or (
                scheduler and scheduler["state"] == "COMPLETED"):
            row["status"] = "failed"
        return row
    observed_runtime = read_runtime_identity(path)
    if observed_runtime != runtime_identity:
        raise ValueError(f"Fit uses a different package or runtime lock in {name}")
    job = marker.read_text().strip()
    if scheduler and (job != scheduler["raw"] or scheduler["state"] != "COMPLETED"
                      or scheduler["exit_code"] != "0:0"):
        raise ValueError(f"Terminal receipt differs from the planned Slurm task for {name}")
    state, code, cores = jobs[job]
    if (state, code) != ("COMPLETED", "0:0") or (path / "exit-code").read_text().strip() != "0":
        raise ValueError(f"Slurm exit differs from the terminal receipt for {name}")
    plan = json.loads((path / "plan.json").read_text())
    result = json.loads((path / "result.json").read_text())
    checked = {"dataset": dataset, "method": method, "seed": seed,
               "workers": workers, "physical_cpu_count": workers}
    if any(plan[field] != value for field, value in checked.items()):
        raise ValueError(f"Unexpected worker binding or plan for {name}")
    allocated = check_allocation(path, dataset, workers, cores)
    if result["status"] != "pass" or result["actual_optimizer"] != "cpu" or (
            result["storage"] != "resident" or result["knn_seconds"] != 0 or
            result["requested_host_workers"] != workers or
            result["input_sha256"] != plan["input_sha256"] or
            not 0 <= result["measured_input_graph_recall"] <= 1 or
            result["neighbor_manifest_sha256"] != plan["neighbor_manifest_sha256"]):
        raise ValueError(f"Unexpected embedding route or audit in {name}")
    layout = result["quality"]
    trust = layout["trustworthiness_at_30"]
    preservation = layout["preservation_at_30"]
    seconds = result["full_embedding_seconds"]
    if not (math.isfinite(seconds) and seconds > 0 and 0 <= trust <= 1 and
            0 <= preservation <= 1):
        raise ValueError(f"Invalid timing or quality in {name}")
    rss = re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)",
                    (path / "process-peak.txt").read_text())
    cpu = json.loads((path / "hardware.json").read_text())["lscpu"]
    model = next(item["data"] for item in cpu if item["field"] == "Model name:")
    row.update(status="pass", job=job, allocated_cores=allocated, bound_cores=workers,
               cpu_model=model, input_sha256=result["input_sha256"],
               image_sha256=(path / "image.sha256").read_text().split()[0],
               graph_manifest_sha256=result["neighbor_manifest_sha256"],
               rows=plan["rows"], call_seconds=seconds, worker_peak_rss_kib=int(rss.group(1)) if rss else None,
               trustworthiness_at_30=trust, preservation_at_30=preservation,
               **observed_runtime)
    if call_rss:
        value = result["rss_through_call_kib"]
        if (not math.isfinite(value) or value <= 0 or
                (rss and value > int(rss.group(1)))):
            raise ValueError(f"Invalid through-call RSS in {name}")
        row["rss_through_call_kib"] = value
    if native_workers:
        value = result["native_host_workers"]
        if (type(value) is not int or not 1 <= value <= workers or
                plan["rows"] > 50000 and value != workers or
                result["native_worker_scope"] != "native_resident_optimizer_team"):
            raise ValueError(f"Invalid native worker count in {name}")
        row["native_host_workers"] = value
    return row


def summarize(cells):
    groups = []
    fields = ("call_seconds", "worker_peak_rss_kib", "trustworthiness_at_30",
              "preservation_at_30")
    if "rss_through_call_kib" in cells[0]:
        fields += ("rss_through_call_kib",)
    matched = ("cpu_model", "input_sha256", "image_sha256", "graph_manifest_sha256",
               "source_lock_sha256", "runtime_overlay_sha256")
    native_workers = "native_host_workers" in cells[0]
    group_identity = matched + (("native_host_workers",) if native_workers else ())
    for method, workers in itertools.product(METHODS, WORKERS):
        cases = [c for c in cells if c["method"] == method and c["workers"] == workers]
        passing = [c for c in cases if c["status"] == "pass"]
        complete = len(passing) == len(SEEDS) and all(
            len({c[k] for c in passing}) == 1 for k in group_identity)
        single = (cases[0]["status"] == "pass" and cases[0]["call_seconds"] > 3600
                  and all(c["status"] == "not_run_replication_policy" for c in cases[1:]))
        status = "complete" if complete else "single_repetition" if single else "incomplete"
        row = dict(dataset=cases[0]["dataset"], method=method, workers=workers,
                   passing_seeds=len(passing), status=status,
                   rows=passing[0]["rows"] if complete or single else None,
                   **{key: passing[0][key] if complete or single else None for key in matched})
        if native_workers:
            row["native_host_workers"] = passing[0]["native_host_workers"] if complete or single else None
        for field in fields:
            values = [c[field] for c in passing]
            field_median = median(values) if complete and None not in values else None
            row["median_" + field] = field_median
            row["reported_" + field] = cases[0][field] if single else field_median
        groups.append(row)
    for row in groups:
        control = next(c for c in groups if c["method"] == row["method"] and c["workers"] == 1)
        matched_baseline = (row["rows"] is not None and row["rows"] > 50000 and
            row["reported_call_seconds"] is not None and
            control["reported_call_seconds"] is not None and
            all(row[key] == control[key] for key in matched))
        speedup = (control["reported_call_seconds"] / row["reported_call_seconds"]
                   if matched_baseline else None)
        row["speedup_vs_one_bound_core"] = speedup
        row["efficiency_per_bound_core"] = (
            speedup / row["workers"] if speedup is not None else None)
        row["efficiency_per_native_worker"] = (
            speedup / row["native_host_workers"]
            if speedup is not None and native_workers else None)
        row["baseline_passing_seeds"] = (
            control["passing_seeds"] if matched_baseline else None)
    return groups


def save_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def apply_scheduler_skip(cells, accounting, array):
    """Accept the explicit cancellation of never-started repeats of a long first fit."""
    allocated, tasks = set(), {}
    canceled = set()
    for raw, job, state, code, cores, node, *timing in accounting:
        if not job.startswith(f"{array}_"):
            continue
        task = job.split("_", 1)[1]
        if task.isdigit():
            tasks[raw] = int(task)
            if node != "None assigned" or int(cores) > 0:
                allocated.add(int(task))
        if (state.startswith("CANCELLED") and code == "0:0" and node == "None assigned"
                and timing == ["00:00:00", "None"]):
            group = re.fullmatch(r"\[(\d+)-(\d+)%1\]", task)
            canceled.update(range(int(group[1]), int(group[2]) + 1) if group else [int(task)])
    # A separately allocated task takes precedence over a grouped array cancel.
    canceled -= allocated
    for first in cells:
        if first["seed"] != 42 or first["status"] != "pass" or first["call_seconds"] <= 3600:
            continue
        index = 3 * METHODS.index(first["method"])
        if tasks.get(first["job"]) != index or not canceled or not canceled <= {index + 1, index + 2}:
            continue
        repeats = [cell for cell in cells if cell["method"] == first["method"]
                   and cell["workers"] == first["workers"] and cell["seed"] != 42
                   and index + cell["seed"] - 42 in canceled]
        if len(repeats) != len(canceled) or any(cell["status"] not in {"pending", "cancelled"} for cell in repeats):
            raise ValueError(f"Unexpected repeat receipts for array {array}")
        for repeat in repeats:
            repeat["status"] = "not_run_replication_policy"
            repeat["job"] = f"{array}_{index + repeat['seed'] - 42}"
        return
    raise ValueError(f"Missing never-started repeats or matching long first fit in array {array}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scheduler-repetition-skip", action="append", default=[],
                        help="Array with queued repeats canceled before allocation.")
    parser.add_argument("--call-rss", action="store_true",
                        help="Include process high-water RSS recorded at fit return.")
    parser.add_argument("--native-workers", action="store_true",
                        help="Record and verify the package's native CPU worker count.")
    args = parser.parse_args()
    jobs = {}
    accounting = list(accounting_rows((args.source / "slurm-raw.tsv").read_text()))
    ledger = args.source.parent / "submission.tsv"
    tasks = case_tasks(accounting, read_submissions(ledger), args.dataset) if ledger.is_file() else {}
    for raw, _, state, code, cores, *_ in accounting:
        if raw.isdigit():
            jobs[raw] = (state, code, int(cores))
    runtime_identity = read_runtime_identity(args.source.parent)
    cells = [read_case(args.source, jobs, args.dataset, cores, method, seed, runtime_identity,
                       call_rss=args.call_rss, native_workers=args.native_workers,
                       scheduler=tasks.get((cores, method, seed)))
             for cores, method, seed in itertools.product(WORKERS, METHODS, SEEDS)]
    for array in args.scheduler_repetition_skip:
        apply_scheduler_skip(cells, accounting, array)
    args.output.mkdir()
    save_csv(args.output / "cells.csv", cells)
    save_csv(args.output / "medians.csv", summarize(cells))


if __name__ == "__main__":
    main()
