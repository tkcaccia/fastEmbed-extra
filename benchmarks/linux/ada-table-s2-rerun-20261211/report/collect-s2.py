"""Collect the resident Table S2 results and identify material fastEmbedR slowdowns."""

import csv
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path


TERMINAL_FAILURES = {
    "audit_failed", "blocked_by_qualification", "failed", "missing_receipt",
    "scheduler_timeout", "process_timeout", "memory_limit", "fit_time_limit",
    "killed_unclassified", "unavailable", "unsupported", "recall_miss",
}


def load_module(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def account_index(path):
    with path.open(newline="") as stream:
        records = csv.DictReader(stream, delimiter="|")
        return {key: row for row in records for key in (row["JobIDRaw"], row["JobID"]) if key}


def state(row):
    return row.get("State", "").split(" ", 1)[0].rstrip("+")


def validate_passing(case, attempt, expected_source):
    fit = read_json(case / "fit-budget.json")
    layout = read_json(case / "layout-audit.json")
    source = report.read_one(case / "input.csv")
    if not (
        len((case / "physical-cores.txt").read_text().splitlines()) == 4
        and attempt["cpu_model"] == "Intel(R) Xeon(R) Gold 6442Y"
        and (case / "source-lock.tsv").read_bytes() == expected_source
        and fit["status"] == "finished" and fit["fit_limit_seconds"] == 7200
        and layout["status"] == "pass" and layout["rows"] == int(source["n"])
        and layout["dimensions"] == 2 and layout["quality_rows"] == attempt["quality_rows"]
        and layout["selection_sha256"] == source["selected_rows_sha256"]
        and re.fullmatch(r"[0-9a-f]{64}", layout["layout_sha256"])
    ):
        raise ValueError("Full output, hardware, package or timing evidence is inconsistent.")
    return layout


def classify(case, attempt, accounting):
    observed = state(accounting)
    budget = read_json(case / "fit-budget.json")
    if observed == "OUT_OF_MEMORY":
        return "memory_limit"
    if budget.get("status") in {"fit_timeout", "fit_budget_exceeded"}:
        return "fit_time_limit"
    if budget.get("status") in {"setup_timeout", "audit_timeout"}:
        return "process_timeout"
    if observed == "TIMEOUT":
        return "scheduler_timeout"
    status = attempt["status"]
    return status if status in {"pass", report.REPLICATION_SKIP, *TERMINAL_FAILURES} else "failed"


def collect_group_index(root):
    with (root / "benchmark/groups.tsv").open(newline="") as stream:
        groups = {tuple(row): index for index, row in enumerate(csv.reader(stream, delimiter="\t"))}
    rows = report.rows(root / "submission.tsv", "\t")
    phases = {row["phase"]: row["job_id"] for row in rows}
    return {
        group: f"{phases['qualification_cases' if index in {0, 2, 5, 6, 10} else 'remaining_cases']}_{index}"
        for group, index in groups.items()
    }, phases["qualification_review"], phases["qualification_cases"]


def collect_seed(benchmark, spec, group_job, account, gate_passed, source_lock):
    dataset, runner, method, seed = report.grouping_key(spec)
    path = benchmark / "cases" / f"{dataset}__{method}__s{seed}"
    attempt = dict(spec, slurm_job="", run=benchmark.name)
    layout = {}
    resolved = {}
    if not (path / "case.tsv").is_file():
        completion = "blocked_by_qualification" if not gate_passed and not path.exists() else "missing_receipt"
        attempt["status"] = completion
    else:
        try:
            attempt = report.read_attempt(benchmark, path, spec, {})
            completion = classify(path, attempt, account.get(attempt["slurm_job"], {}))
            if completion == "pass":
                layout = validate_passing(path, attempt, source_lock)
                directory = path / "results" if runner == "python" else (
                    path / "workflow_comparators" / "r_cpu" / dataset / method
                )
                fit = report.read_one(directory / "result.csv")
                resolved = {key: fit.get(key) for key in (
                    "timing_boundary", "implementation_version", "comparison_contract",
                    "perplexity", "n_neighbors", "early_iterations", "normal_iterations",
                    "epochs_value", "optimizer", "learning_rate_value", "min_dist_value",
                    "graph_mode", "initialization_requested", "neighbor_repair_changed_rows",
                    "neighbor_repair_slots", "neighbor_repair_skip_reason",
                )}
        except (OSError, ValueError, KeyError, TypeError, StopIteration, csv.Error) as error:
            completion = "audit_failed"
            attempt["prior_error"] = str(error)
    attempt["status"] = completion
    attempt["failure_reason"] = {
        "fit_time_limit": "timeout", "memory_limit": "memory_limit",
        "process_timeout": report.PROCESS_TIMEOUT,
    }.get(completion, completion)
    if completion != "pass":
        attempt["seconds"] = None
    attempt.update(group_job=group_job, scheduler_state=state(account.get(group_job, {})),
                   layout_sha256=layout.get("layout_sha256"), **resolved)
    return attempt


def main(root, out):
    global report
    benchmark = root / "benchmark"
    recipe = Path(__file__).resolve().parent
    report = load_module("historical", benchmark / "report-ada-comparators.py")
    comparer = load_module("comparer", recipe / "compare-s2-timings.py")
    comparer.TERMINAL.update(TERMINAL_FAILURES)
    plan = report.rows(benchmark / "plan.tsv", "\t")
    keyed_plan = {report.grouping_key(spec): spec for spec in plan}
    if len(plan) != 462 or len(keyed_plan) != 462:
        raise ValueError("The new plan must contain all 462 original assignments.")
    groups, gate_id, pilot_id = collect_group_index(root)
    if len(groups) != 154:
        raise ValueError("The new plan must contain all 154 method and dataset combinations.")
    account = account_index(out / "scheduler.tsv")
    gate = root / "qualification/terminal.tsv"
    gate_passed = gate.is_file() and gate.read_text().strip() == f"{gate_id}\tverified\t0"
    lock = (benchmark / "source-lock.tsv").read_bytes()
    indexed = {
        identity: [collect_seed(
            benchmark, spec, groups[identity[:-1]], account,
            gate_passed or groups[identity[:-1]].startswith(f"{pilot_id}_"), lock,
        )]
        for identity, spec in keyed_plan.items()
    }
    seeds, cells = report.aggregate(
        keyed_plan, indexed, benchmark.name, detailed_failures=True, skips={},
        budget_report=True, separate_process_timeouts=True,
    )
    dispositions = []
    for seed in seeds:
        observed = indexed[report.grouping_key(seed)][0]
        dispositions.append(dict(
            **seed, completion_disposition=observed["status"],
            group_job=observed["group_job"], scheduler_state=observed["scheduler_state"],
        ))
    patterns = Counter(row["completion_disposition"] for row in dispositions)
    for cell in cells:
        attempts = [
            indexed[(cell["dataset"], cell["runner"], cell["method"], seed)][0]
            for seed in ("42", "43", "44")
        ]
        cell["seed_dispositions"] = "; ".join(f"{a['seed']} {a['status']}" for a in attempts)
        first = attempts[0]
        if cell["status"] == "single_repetition":
            cell["observed_worker_peak_rss_kib"] = first["worker_peak_rss_kib"]
    attempt_rows = [
        {**dict.fromkeys(report.COMPACT_FIELDS), **group[0]} for group in indexed.values()
    ]
    report.write_csv(out / "attempts.csv", attempt_rows)
    report.write_csv(out / "completion-audit.csv", dispositions)
    report.write_csv(out / "method-cells.csv", cells)
    (out / "completion-summary.json").write_text(json.dumps(dict(
        planned_assignments=len(plan), method_cells=len(cells), qualification_passed=gate_passed,
        dispositions=dict(patterns),
    ), indent=2) + "\n")
    sys.argv = [
        str(recipe / "compare-s2-timings.py"),
        str(root / "input-recipe/baseline-cases.csv"), str(out / "attempts.csv"),
        str(out / "completion-audit.csv"), str(out / "comparison"),
    ]
    comparer.main()


if __name__ == "__main__":
    main(*(Path(name).resolve(strict=True) for name in sys.argv[1:]))
