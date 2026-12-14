"""Build the eleven-data-set CPU comparator table and timing-scope figures."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
from statistics import median


METHODS = {
    "pca": (("fastembedr_pca", "irlba_pca"), ("sklearn_pca",)),
    "tsne": (("fastembedr_tsne", "rtsne", "fitsne"),
             ("sklearn_tsne", "python_opentsne")),
    "umap": (("fastembedr_umap", "fastembedr_umap_binary", "uwot",
              "uwot_fast_sgd", "r_umap"), ("python_umap",)),
}
LABELS = {
    "fastembedr_pca": "fastEmbedR", "irlba_pca": "irlba", "sklearn_pca": "scikit-learn",
    "fastembedr_tsne": "fastEmbedR", "rtsne": "Rtsne", "fitsne": "FIt-SNE",
    "sklearn_tsne": "scikit-learn", "python_opentsne": "openTSNE",
    "fastembedr_umap": "fastEmbedR", "fastembedr_umap_binary": "fastEmbedR\nbinary",
    "uwot": "uwot", "uwot_fast_sgd": "uwot\nfast SGD", "r_umap": "umap",
    "python_umap": "umap-learn",
    "FlowRepository_FR-FCM-ZYRM_files": "FlowRepository",
    "Macosko2015_retina": "Macosko retina", "imagenet": "ImageNet",
}
PASSING = ("pass", "recall_miss")
UNAVAILABLE = ("unsupported", "unavailable")
REPLICATION_SKIP = "not_run_replication_policy"
FIT_BUDGET_EXCEEDED = "fit_budget_exceeded"
PROCESS_TIMEOUT = "legacy_process_timeout"
LONG_CALL_SECONDS = 3600
SCHEDULER_FAILURES = {"timeout": "timeout_attempts", "memory_limit": "memory_limit_attempts"}
QUALITY_FIELDS = ("trustworthiness", "preserve_at_30", "retained_variance_fraction",
                  "reconstruction_relative_l2")
STAGE_FIELDS = ("preprocess_median_sec", "knn_median_sec",
                "initialization_median_sec", "embedding_median_sec")
COMPACT_FIELDS = (
    "dataset", "runner", "method", "seed", "workers", "timeout_s", "run",
    "slurm_job", "status", "scope", "seconds", "worker_peak_rss_kib",
    "cpu_model", "image_sha256", "feature_sha256", "quality_input_identity",
    "recall_at_30", "minimum_recall_half", "exact_query_count", "recall_audit_scope",
    "actual_backend", "knn_boundary", "quality_rows", *QUALITY_FIELDS, *STAGE_FIELDS,
)


def rows(path, delimiter=","):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def read_one(path, delimiter=","):
    content = rows(path, delimiter)
    if len(content) != 1:
        raise ValueError(f"Expected exactly one row in {path}")
    return content[0]


def write_csv(path, content):
    fields = list(dict.fromkeys(field for row in content for field in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(content)


def grouping_key(row):
    return tuple(row[k] for k in ("dataset", "runner", "method", "seed"))


def optional_number(row, name):
    value = row.get(name)
    if value is None or value.lower() in ("", "na", "nan"):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"Invalid {name}: {value}")
    return number


def read_same_fit_recall(path, fit, status):
    evidence = json.loads((path / "knn-audit.json").read_text())
    halves = evidence["mean_recall_by_half"]
    mean_recall = evidence["mean_recall"]
    if (evidence["scope"] != "same_timed_public_call"
            or evidence["independent_reference"] != "independent_float64_blas_l2"
            or evidence["reference_rows"] != int(fit["n"])
            or evidence["query_rows"] != 512
            or len(halves) != 2 or any(not 0 <= x <= 1 for x in halves)
            or not math.isclose(mean_recall, sum(halves) / 2)
            or evidence["status"] != status
            or (status == "pass") != (min(halves) >= .99)):
        raise ValueError(f"Invalid same-fit recall receipt at {path}")
    samples = rows(path / "knn-audit.json.csv")
    ids = {int(row["row"]) for row in samples}
    pilot = set(evidence["native_hnsw"]["pilot_row_ids"])
    if (len(samples) != 512 or len(ids) != 512 or len(pilot) != 256
            or min(ids) < 1 or max(ids) > int(fit["n"]) or ids.intersection(pilot)):
        raise ValueError(f"Invalid independent query selection at {path}")
    for half, measured in enumerate(halves, 1):
        values = [float(r["recall"]) for r in samples if r["half"] == str(half)]
        if (len(values) != 256 or any(not 0 <= x <= 1 for x in values)
                or not math.isclose(sum(values) / 256, measured)):
            raise ValueError(f"Recall half {half} disagrees with query scores at {path}")
    return dict(recall_at_30=mean_recall, minimum_recall_half=min(halves),
                exact_query_count=evidence["query_rows"],
                recall_audit_scope=evidence["scope"])


def qualifying_first_fit(root, path, spec, recall):
    if spec["seed"] not in ("43", "44"):
        return None
    first = dict(spec, seed="42")
    baseline = root / "cases" / f'{first["dataset"]}__{first["method"]}__s42'
    terminal = baseline / "terminal.tsv"
    if (not terminal.is_file() or not (baseline / "exit-code").is_file()
            or terminal.read_text().strip() != "pass\t0"):
        return None
    matched = ("image.sha256", "source-lock.tsv", "input.csv", "quality-inputs.sha256")
    if any((baseline / name).read_bytes() != (path / name).read_bytes() for name in matched):
        return None
    fit = read_attempt(root, baseline, first, recall)
    return fit if fit["status"] in PASSING and fit["seconds"] > LONG_CALL_SECONDS else None


def replication_receipt(first):
    return dict(status=REPLICATION_SKIP, baseline_case=first["case_path"],
                baseline_slurm_job=first["slurm_job"], baseline_call_seconds=first["seconds"],
                cutoff_seconds=LONG_CALL_SECONDS, worker_started=False)


def attempt_input_identity(path, source):
    model = next(row["data"] for row in json.loads((path / "hardware.json").read_text())["lscpu"]
                 if row["field"] == "Model name:")
    return dict(cpu_model=model,
                image_sha256=(path / "image.sha256").read_text().split()[0],
                feature_sha256=source["feature_sha256"],
                quality_input_identity=" ".join(
                    row.split()[0] for row in (path / "quality-inputs.sha256").read_text().splitlines()))


def read_attempt(root, path, spec, recall):
    job = read_one(path / "case.tsv", "\t")
    key = grouping_key(job)
    if any(job[field] != value for field, value in spec.items() if field in job):
        raise ValueError(f"Job parameters differ from the frozen plan in {path}")
    attempt = dict(**spec, run=root.name, slurm_job=job["slurm_job"],
                   case_path=str(path.relative_to(root)), status="running_or_incomplete",
                   scope=None, seconds=None, worker_peak_rss_kib=None, cpu_model=None,
                   image_sha256=None, feature_sha256=None, quality_input_identity=None,
                   recall_at_30=None, minimum_recall_half=None, exact_query_count=None,
                   recall_audit_scope=None, prior_error=None, actual_backend=None,
                   knn_engine=None, knn_boundary=None, quality_rows=None,
                   **dict.fromkeys((*QUALITY_FIELDS, *STAGE_FIELDS)))
    terminal = path / "terminal.tsv"
    if not terminal.is_file():
        if (path / "exit-code").is_file():
            attempt["status"] = "failed"
            attempt["prior_error"] = "Worker exited without a passing terminal receipt"
        return attempt
    status, code = terminal.read_text().strip().split("\t")
    attempt["status"] = status
    if status == REPLICATION_SKIP:
        first = qualifying_first_fit(root, path, spec, recall)
        receipt = json.loads((path / "replication-policy.json").read_text())
        if (first is None or receipt != replication_receipt(first) or code != "0"
                or (path / "exit-code").read_text().strip() != "0"
                or (path / "command-argv.txt").exists() or (path / "process.time.txt").exists()):
            raise ValueError(f"Invalid worker repetition disposition in {path}")
        return attempt
    directory = path / "results" if spec["runner"] == "python" else (
        path / "workflow_comparators" / "r_cpu" / spec["dataset"] / spec["method"])
    if status not in PASSING:
        if (directory / "status.csv").is_file():
            attempt["prior_error"] = read_one(directory / "status.csv").get("error", "")
        return attempt
    if code != "0" or (path / "exit-code").read_text().strip() != "0":
        raise ValueError(f"Passing Slurm receipt contradicts exit status at {path}")
    fit = read_one(directory / "result.csv")
    source = read_one(path / "input.csv")
    same = (fit["dataset"], spec["runner"], fit["method"], fit["seed"]) == key
    scope = fit["timing_scope"]
    expected = ("direct_Python_fit",) if spec["runner"] == "python" else (
        "R_public_fit", "R_workflow_fit")
    seconds = float(fit["elapsed_median_sec"])
    if not (same and scope in expected and math.isfinite(seconds) and seconds > 0
            and fit["backend"] == "cpu" and fit["timing_eligible"].lower() == "true"
            and fit["timing_policy"] == "one_fit_per_process" and fit["timing_reps"] == "1"
            and fit["feature_sha256"] == source["feature_sha256"]
            and fit["n"] == source["n"] and fit["p"] == source["p"]):
        raise ValueError(f"Invalid source or fit timing at {path}")
    family = fit["family"]
    quality_rows = int(fit["quality_sample_n"])
    scope_quality = ("not_applicable" if family == "pca" else
        "internal_to_fit_call" if spec["runner"] == "python" else "internal_to_public_call")
    quality = {key: optional_number(fit, key) for key in QUALITY_FIELDS}
    if (fit["knn_boundary"] != scope_quality or not 0 < quality_rows <= int(fit["n"])
            or fit["actual_backend"] not in ("cpu", "cpu_covariance", "cpu_rsvd")):
        raise ValueError(f"Unexpected backend, quality selection or KNN boundary at {path}")
    if fit["quality_deferred"].lower() != "true":
        expected_quality = QUALITY_FIELDS[2:] if family == "pca" else QUALITY_FIELDS[:2]
        if any(quality[field] is None for field in expected_quality):
            raise ValueError(f"Missing {family} quality result at {path}")
    rss = re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)",
                    (path / "process.time.txt").read_text())
    attempt.update(scope=scope, seconds=seconds, **attempt_input_identity(path, source),
                   worker_peak_rss_kib=int(rss.group(1)) if rss else None,
                   actual_backend=fit["actual_backend"], knn_engine=fit.get("nn_engine") or None,
                   knn_boundary=fit["knn_boundary"], quality_rows=quality_rows, **quality,
                   **{key: optional_number(fit, key) for key in STAGE_FIELDS})
    if (path / "knn-audit.json").is_file():
        attempt.update(read_same_fit_recall(path, fit, status))
        return attempt
    measured = recall.get((root.name, job["slurm_job"]))
    if status == "recall_miss" and (measured is None or measured >= .99):
        raise ValueError(f"Missing or contradictory recall miss at {path}")
    if measured is not None:
        attempt["recall_at_30"] = measured
        attempt["recall_audit_scope"] = "external_case_audit"
        if measured < .99:
            attempt["status"] = "recall_miss"
    return attempt


def choose_attempt(cases, runner, preferred_python):
    accepted = [r for r in cases if r["status"] in PASSING
                and (runner != "python" or r["run"] == preferred_python)]
    if len(accepted) > 1:
        raise ValueError("Multiple eligible receipts for one planned seed")
    if accepted:
        return accepted[0], accepted[0]["status"]
    latest = next((r for r in reversed(cases)
                   if runner != "python" or r["run"] == preferred_python), None)
    if latest:
        return latest, latest["status"]
    return None, "pending"


def read_repetition_dispositions(path, plan, attempts, preferred_python):
    records = [line.split("|") for line in path.read_text().splitlines()]
    canceled = set()
    for record in records:
        if (len(record) != 8 or not record[2].startswith("CANCELLED")
                or record[3] != "0:0" or record[-3:] != ["None assigned", "00:00:00", "None"]):
            continue
        group = re.fullmatch(r"(\d+)_\[(\d+)-(\d+)%1\]", record[1])
        if group:
            canceled.update(f"{group[1]}_{task}" for task in range(int(group[2]), int(group[3]) + 1))
    order = tuple(plan)
    skips = {}
    for record in records:
        if record[0] != "before":
            continue
        _, job, dataset, runner, method, seed, state = record
        key = (dataset, runner, method, seed)
        index = int(job.split("_", 1)[1])
        first, status = choose_attempt(attempts.get((*key[:-1], "42"), []),
                                      runner, preferred_python)
        if (job not in canceled or state != "PENDING" or seed not in ("43", "44")
                or not 0 <= index < len(order) or order[index] != key or key in skips
                or status != "pass" or first["seconds"] <= LONG_CALL_SECONDS
                or attempts.get(key)):
            raise ValueError(f"Invalid one-hour repetition disposition for {job}")
        skips[key] = job
    if not skips:
        raise ValueError("No verified scheduler repetition dispositions")
    return skips


def aggregate(plan, attempts, preferred_python, detailed_failures=False, skips=None,
              budget_report=False, corrected_runs=(), capped_runs=(), separate_process_timeouts=False):
    seeds = []
    groups = defaultdict(list)
    failures = dict(SCHEDULER_FAILURES)
    if separate_process_timeouts:
        failures[PROCESS_TIMEOUT] = "process_timeout_attempts"
    report_policy = skips is not None or any(
        case["status"] == REPLICATION_SKIP for cases in attempts.values() for case in cases)
    skips = skips or {}
    for key, spec in plan.items():
        cases = attempts.get(key, [])
        corrected = [case for case in cases if case["run"] in corrected_runs]
        retries = [case for case in cases if case["run"] in capped_runs]
        original = [case for case in cases if case["run"] not in capped_runs]
        selected, status = choose_attempt(corrected or original, spec["runner"], preferred_python)
        passing_retry = next((case for case in retries if case["status"] == "pass"), None)
        if retries and status != "pass" and (passing_retry or status not in PASSING):
            selected = passing_retry or next((case for case in retries if case["status"] in PASSING), retries[-1])
            status = selected["status"]
        failed = sum(c["status"] not in (*PASSING, "running_or_incomplete", "pending",
                                        REPLICATION_SKIP, FIT_BUDGET_EXCEEDED)
                     and c["status"] not in UNAVAILABLE
                     for c in cases)
        row = dict(**spec, status=status, prior_failures=failed,
                   selected_run=selected["run"] if selected else "",
                   slurm_job=selected["slurm_job"] if selected else "",
                   seconds=selected["seconds"] if selected else None)
        if report_policy:
            row["policy_skipped_job"] = (skips.get(key, "") or
                (selected["slurm_job"] if status == REPLICATION_SKIP else ""))
            if key in skips:
                row["status"] = REPLICATION_SKIP
        if detailed_failures:
            row.update({field: sum(c["failure_reason"] == reason for c in cases)
                        for reason, field in failures.items()})
        if budget_report:
            row["over_budget_attempts"] = sum(c["status"] == FIT_BUDGET_EXCEEDED for c in cases)
        if capped_runs:
            row["selected_fit_limit_s"] = (selected["timeout_s"]
                                           if selected and selected["run"] in capped_runs else None)
        if corrected_runs:
            row["corrected_image_sha256"] = selected["image_sha256"] if corrected else None
        seeds.append(row)
        groups[key[:-1]].append((row, selected))
    summary = []
    lock_fields = ("scope", "cpu_model", "image_sha256", "feature_sha256",
                   "quality_input_identity", "actual_backend", "knn_boundary", "quality_rows")
    for (dataset, runner, method), group in groups.items():
        assert {r["seed"] for r, _ in group} == {"42", "43", "44"}
        passed = [a for r, a in group if r["status"] == "pass"]
        count_failed = sum(r["prior_failures"] for r, _ in group)
        misses = sum(r["status"] == "recall_miss" for r, _ in group)
        unavailable = sum(r["status"] in UNAVAILABLE for r, _ in group)
        complete = len(passed) == 3 and all(len({r[k] for r in passed}) == 1
                                            for k in lock_fields)
        omitted = sum(r["status"] == REPLICATION_SKIP for r, _ in group)
        single = len(passed) == 1 and omitted == 2
        status = "pass" if complete else "recall_miss" if misses else (
            "single_repetition" if single else "mismatched" if len(passed) == 3 else
            "unavailable" if unavailable else "incomplete")
        uses_knn = method not in METHODS["pca"][0] + METHODS["pca"][1]
        unchecked = sum(r["recall_at_30"] is None for r in passed) if uses_knn else 0
        estimates = {}
        for key in ("seconds", "worker_peak_rss_kib", *QUALITY_FIELDS, *STAGE_FIELDS,
                    "recall_at_30"):
            values = [r[key] for r in passed]
            estimates["median_" + key] = (
                median(values) if complete and all(value is not None for value in values) else None)
        summary.append(dict(dataset=dataset, runner=runner, method=method, status=status,
            passing_seeds=len(passed), prior_failures=count_failed, recall_misses=misses,
            recall_unmeasured_seeds=unchecked, unavailable_seeds=unavailable,
            timing_scope=passed[0]["scope"] if complete or single else None,
            actual_backend=passed[0]["actual_backend"] if complete or single else None,
            quality_rows=passed[0]["quality_rows"] if complete or single else None,
            job_ids=" ".join(r["slurm_job"] for r in passed), **estimates))
        if report_policy:
            summary[-1].update(policy_skipped_seeds=omitted,
                               observed_seconds=passed[0]["seconds"] if single else None)
        if detailed_failures:
            summary[-1].update({field: sum(r[field] for r, _ in group)
                                for field in failures.values()})
        if budget_report:
            summary[-1]["over_budget_attempts"] = sum(r["over_budget_attempts"] for r, _ in group)
        if corrected_runs:
            images = {r["corrected_image_sha256"] for r, _ in group if r["corrected_image_sha256"]}
            summary[-1]["corrected_image_sha256"] = next(iter(images)) if len(images) == 1 else None
    return seeds, summary


def timing_marks(cell, workflow_marks=False):
    single = cell["status"] == "single_repetition"
    timeouts = cell.get("timeout_attempts", 0)
    memory_limits = cell.get("memory_limit_attempts", 0)
    process_timeouts = cell.get("process_timeout_attempts", 0)
    markers = (
        ("S", 0 if single else cell.get("policy_skipped_seeds", 0)),
        ("R", cell["recall_misses"]), ("T", timeouts), ("O", memory_limits), ("L", process_timeouts),
        ("B", cell.get("over_budget_attempts", 0)),
        ("F", cell["prior_failures"] - timeouts - memory_limits - process_timeouts),
        ("U", cell["unavailable_seeds"]),
    )
    marks = [f"{mark}{total}" for mark, total in markers if total]
    if cell["status"] == "mismatched":
        marks.append("M")
    if cell.get("corrected_image_sha256"):
        marks.append("C")
    if cell["recall_unmeasured_seeds"]:
        marks.append(f'N{cell["recall_unmeasured_seeds"]}')
    if workflow_marks and cell["timing_scope"] == "R_workflow_fit":
        marks.append("W")
    return marks


def latex_table(directory, datasets, summary, memory_limit_mib=None, fit_limit_seconds=None):
    allocation = (f"Each job was allocated {memory_limit_mib:,} MiB "
                  f"({memory_limit_mib / 1024:.2f} GiB) of RAM. "
                  if memory_limit_mib else "")
    budget = (f"Timing eligibility uses a {fit_limit_seconds:,}-second fit budget. "
              if fit_limit_seconds else "")
    distinguish = any("process_timeout_attempts" in row for row in summary)
    timeout_label = "timed-fit timeouts" if distinguish else "time limits"
    cells = {(row["dataset"], row["method"]): row for row in summary}
    families = {"pca": "A. PCA", "tsne": "B. t-SNE", "umap": "C. UMAP"}
    end = r" \\"
    lines = [r"\begin{table}[p]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Elapsed seconds for full-matrix resident CPU fits on Intel Xeon Gold 6442Y",
             "processors with four requested workers. " + allocation + budget +
             "Values are medians of three passing timing",
             "audits, daggered single observations, or passing seed counts. Status codes apply",
             r"to individual cells.}\label{tab:ada-cpu-workflow}"]
    for family, (r_methods, py_methods) in METHODS.items():
        methods = r_methods + py_methods
        r_title = "R calls and workflows" if family == "tsne" else "R public calls"
        width = len(methods) + 1
        split = len(r_methods) + 1
        headers = [r"\shortstack[r]{" + LABELS[method].replace("\n", r"\\") + "}"
                   for method in methods]
        lines.append(r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l"
                     + "r" * len(methods) + "@{}}")
        if family == "pca":
            lines.append(r"\toprule")
        lines.extend((
            rf"\multicolumn{{{width}}}{{@{{}}l}}{{\textbf{{{families[family]}}}}}" + end,
            rf" & \multicolumn{{{len(r_methods)}}}{{c}}{{{r_title}}}"
            rf" & \multicolumn{{{len(py_methods)}}}{{c}}{{Direct Python fits}}" + end,
            rf"\cmidrule(lr){{2-{split}}}\cmidrule(l){{{split + 1}-{width}}}",
            " & ".join(["Data set", *headers]) + end,
            r"\midrule",
        ))
        for dataset in datasets:
            values = [latex_timing(cells[dataset, method]) for method in methods]
            lines.append(" & ".join([LABELS.get(dataset, dataset), *values]) + end)
        lines.extend((r"\bottomrule", r"\end{tabular*}", r"\par\smallskip"))
    lines.extend((
        r"\begin{minipage}{\textwidth}\footnotesize",
        f"A dagger marks a single long observation. S counts skipped repetitions, T {timeout_label},",
        "O memory limits, F other failures, U unavailable seeds, R recall misses, and N seeds",
        "with unmeasured independent recall. M indicates mismatched fit identities. W identifies",
        r"the PCA initialization included in the \pkg{Rtsne} workflow.",
        *(("L counts legacy process timeouts without a verified fit phase.",) if distinguish else ()),
        *(('B counts measured fits above the specified fit budget.',) if fit_limit_seconds else ()),
        *(("C marks a separately verified corrected-image cohort.",)
          if any(row.get("corrected_image_sha256") for row in summary) else ()),
        r"\end{minipage}", r"\end{table}",
    ))
    (directory / "cpu-runtime-table.tex").write_text("\n".join(lines) + "\n")


def latex_timing(cell):
    status = cell["status"]
    value = (f'{cell["median_seconds"]:.3f}' if status == "pass" else
             f'{cell["observed_seconds"]:.3f}' + r"$^{\dagger}$" if status == "single_repetition"
             else f'{cell["passing_seeds"]}/3')
    marks = timing_marks(cell, workflow_marks=True)
    return value + (r" {\scriptsize " + " ".join(marks) + "}" if marks else "")


def draw_panel(axis, title, datasets, methods, available, workflow_marks=False):
    from matplotlib.patches import Rectangle

    axis.set_xlim(0, len(methods))
    axis.set_ylim(len(datasets), 0)
    axis.set_xticks([i + .5 for i in range(len(methods))],
                    [LABELS[m] for m in methods], fontsize=8.5)
    axis.set_yticks([i + .5 for i in range(len(datasets))],
                    [LABELS.get(d, d) for d in datasets], fontsize=8.5)
    axis.xaxis.tick_top()
    axis.tick_params(length=0, pad=5)
    axis.set_title(title, loc="left", fontsize=10, weight="semibold", pad=35)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for i, dataset in enumerate(datasets):
        for j, method in enumerate(methods):
            cell = available[(dataset, method)]
            complete = cell["status"] == "pass"
            single = cell["status"] == "single_repetition"
            failed = cell["prior_failures"]
            misses = cell["recall_misses"]
            count = cell["passing_seeds"]
            color = "#deeee8" if complete else "#fce5de" if failed or misses else "#edf0f3"
            if single:
                color = "#e1eaf6"
            axis.add_patch(Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white"))
            text = (f'{cell["median_seconds"]:.3g}' if complete else
                    f'{cell["observed_seconds"]:.3g}†' if single else f"{count}/3")
            text = " · ".join((text, *timing_marks(cell, workflow_marks)))
            axis.text(j + .5, i + .5, text, ha="center", va="center",
                      fontsize=8.5, color="#162526" if complete else "#3d464e",
                      weight="semibold" if complete or single else "normal")


def figures(directory, datasets, summary, detailed_failures=False, manuscript=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lookup = {(r["dataset"], r["method"]): r for r in summary}
    titles = {"pca": "PCA", "tsne": "t-SNE", "umap": "UMAP"}
    for family, methods in METHODS.items():
        workflow_marks = manuscript and family == "tsne"
        policy = any(r.get("policy_skipped_seeds") and r["method"] in methods[0] + methods[1]
                     for r in summary)
        fig, axes = plt.subplots(2, 1, figsize=(7.55, 8.8))
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=.235, right=.97, top=.855, bottom=.10, hspace=.50)
        fig.text(.235, .97, f"{titles[family]} CPU workflow timing", fontsize=15,
                 weight="semibold", color="#14292f")
        subtitle = ("Seconds from matched audits. † marks a single fit." if policy
                    else "Median seconds from three matching timing audits")
        fig.text(.235, .946, subtitle, fontsize=9, color="#46555c")
        r_title = "R calls and workflows" if workflow_marks else "R public calls"
        for axis, series, title in zip(axes, methods, (r_title, "Python direct fits")):
            draw_panel(axis, title, datasets, series, lookup, workflow_marks)
        legend = ("n/3 = passing seeds   F = failed attempts   R = recall misses",
                  "U = unavailable   M = mismatched identities   N = recall unmeasured")
        if detailed_failures:
            timeout_label = ("timed-fit timeout" if any("process_timeout_attempts" in r for r in summary)
                             else "time limit")
            legend = (f"n/3 = passing seeds   T = {timeout_label}   O = out of memory   F = other failure",
                      "R = recall miss   N = recall unmeasured   U = unavailable   M = mismatched identities")
        for y, line in zip((.06, .04), legend):
            fig.text(.235, y, line, fontsize=8, color="#46555c")
        if policy:
            text = "† = single observation over one hour   S = repeats skipped"
            fig.text(.235, .024 if workflow_marks else .02, text, fontsize=8, color="#46555c")
        extra = []
        if any("over_budget_attempts" in row for row in summary):
            extra.append("B = measured fit above the fit budget")
        if any(row.get("corrected_image_sha256") for row in summary
               if row["method"] in methods[0] + methods[1]):
            extra.append("C = corrected-image cohort")
        if extra:
            fig.text(.235, .078, "   ".join(extra), fontsize=8, color="#46555c")
        bottom = ["W = separate PCA initialization in the R workflow"] if workflow_marks else []
        if any(row.get("process_timeout_attempts") for row in summary
               if row["method"] in methods[0] + methods[1]):
            bottom.append("L = legacy process timeout, fit phase unverified")
        if bottom:
            fig.text(.235, .008, "   ".join(bottom), fontsize=8, color="#46555c")
        fig.savefig(directory / f"cpu-runtime-{family}.pdf",
                    metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


def load_validated_attempts(path, plan, match_timeout=True):
    attempts = defaultdict(list)
    numeric = ("seconds", "worker_peak_rss_kib", "quality_rows", "recall_at_30",
               *QUALITY_FIELDS, *STAGE_FIELDS)
    integer = ("worker_peak_rss_kib", "quality_rows")
    for row in rows(path):
        key = grouping_key(row)
        if any(row[field] != value for field, value in plan[key].items()
               if match_timeout or field != "timeout_s"):
            raise ValueError(f"Attempt differs from the frozen plan: {key}")
        for field in numeric:
            value = optional_number(row, field)
            row[field] = int(value) if value is not None and field in integer else value
        if row["status"] in PASSING and not (row["seconds"] and row["actual_backend"]):
            raise ValueError(f"A validated fit is missing its time or backend: {key}")
        attempts[key].append(row)
    return attempts


def include_corrected_attempts(path, plan, attempts, fit_limit):
    corrected = load_validated_attempts(path, plan, match_timeout=False)
    runs = set()
    groups = defaultdict(list)
    for key, cases in corrected.items():
        case, = cases
        baseline = [fit for batch in attempts.values() for fit in batch
                    if fit["dataset"] == case["dataset"] and fit["status"] in PASSING]
        identity = ("feature_sha256", "quality_input_identity", "cpu_model")
        if not (case["status"] == "pass" and case["runner"] == "r"
                and case["scope"] == "R_public_fit" and case["actual_backend"] == "cpu"
                and 0 < case["seconds"] <= min(fit_limit, int(case["timeout_s"]))
                and case["recall_audit_scope"] == "same_timed_public_call"
                and case["exact_query_count"] == "512" and float(case["minimum_recall_half"]) >= .99
                and any(all(fit[field] == case[field] for field in identity) for fit in baseline)):
            raise ValueError(f"Missing matched evidence for corrected fit {key}")
        groups[key[:-1]].append(case)
        runs.add(case["run"])
    if not groups or any(case["run"] in runs for batch in attempts.values() for case in batch):
        raise ValueError("Corrected fits require a distinct audited cohort")
    for group, cases in groups.items():
        if ({case["seed"] for case in cases} != {"42", "43", "44"}
                or len({(case["run"], case["image_sha256"]) for case in cases}) != 1):
            raise ValueError(f"Incomplete or mismatched corrected cohort for {group}")
    for key, cases in corrected.items():
        attempts.setdefault(key, []).extend(cases)
    return runs


def collect_attempts(roots, plan, recall, completed_only):
    attempts = defaultdict(list)
    for root in roots:
        for case in sorted((root / "cases").glob("*/case.tsv")):
            # The worker writes its exit code after the terminal receipt.
            # Wait for that final write before reading a live run directory.
            exit_code = case.parent / "exit-code"
            if completed_only and (not exit_code.is_file() or not exit_code.stat().st_size):
                continue
            key = grouping_key(read_one(case, "\t"))
            attempts[key].append(read_attempt(root, case.parent, plan[key], recall))
    return attempts


def include_capped_retries(roots, plan, attempts, recall, accounting, fit_limit, memory_limit):
    allocations = {row["JobIDRaw"]: row for row in rows(accounting, "|") if "." not in row["JobIDRaw"]}
    terminal_states = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
                       "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}
    expected_memory = {f"{memory_limit}M", f"{memory_limit / 1024:.2f}G"}
    original_runs = {case["run"] for batch in attempts.values() for case in batch}
    roots_by_name = {root.name: root for root in roots}
    if len(roots_by_name) != len(roots) or roots_by_name.keys() & original_runs:
        raise ValueError("Capped retries require distinct run identities")
    image_identity = ("image_sha256", "feature_sha256", "quality_input_identity", "cpu_model")
    baseline = defaultdict(list)
    for key, batch in attempts.items():
        baseline[key[0]].extend(case for case in batch if case["status"] in PASSING)
    known_jobs = {case["slurm_job"] for batch in attempts.values() for case in batch}
    for root in roots:
        for path in sorted((root / "cases").glob("*/case.tsv")):
            job = read_one(path, "\t")
            allocation = allocations.get(job["slurm_job"])
            if allocation is None or allocation["State"].split()[0] not in terminal_states:
                continue
            key = grouping_key(job)
            spec = dict(plan[key], timeout_s=str(fit_limit))
            budget = read_one(path.parent / "resource-budget.tsv", "\t")
            if (allocation["ReqMem"] not in expected_memory or allocation["ReqCPUS"] != spec["workers"]
                    or budget != {"fit_limit_s": str(fit_limit), "memory_limit_mib": str(memory_limit)}
                    or job["slurm_job"] in known_jobs):
                raise ValueError(f"Invalid capped Slurm allocation at {path}")
            if allocation["State"] == "COMPLETED" and not (path.parent / "exit-code").is_file():
                raise ValueError(f"Completed capped allocation lacks a terminal receipt at {path}")
            case = read_attempt(root, path.parent, spec, recall)
            clock_path = path.parent / "fit-budget.json"
            clock = json.loads(clock_path.read_text()) if clock_path.is_file() else {}
            seconds = clock.get("measured_fit_seconds")
            if clock and clock["fit_limit_seconds"] != fit_limit:
                raise ValueError(f"Fit watchdog disagrees with the frozen limit at {path}")
            if clock.get("status") in ("fit_timeout", FIT_BUDGET_EXCEEDED):
                source = read_one(path.parent / "input.csv")
                identity = attempt_input_identity(path.parent, source)
                if (source["dataset"] != spec["dataset"] or source["full_source"] != "TRUE"
                        or not any(all(fit[field] == identity[field] for field in image_identity)
                                   for fit in baseline[key[0]])):
                    raise ValueError(f"The timed-out fit lacks a matched case identity at {path}")
                case.update(identity)
            if case["status"] in PASSING:
                layout = json.loads((path.parent / "layout-audit.json").read_text())
                source = read_one(path.parent / "input.csv")
                if (allocation["State"] != "COMPLETED" or allocation["ExitCode"] != "0:0"
                        or clock.get("status") != "finished" or not 0 < case["seconds"] <= fit_limit
                        or seconds is None or not math.isclose(seconds, case["seconds"], abs_tol=.001)
                        or layout["status"] != "pass" or layout["rows"] != int(source["n"])
                        or layout["quality_rows"] != int(source["quality_n"])
                        or layout["dimensions"] != 2 or layout["selection_sha256"] != source["selected_rows_sha256"]
                        or not re.fullmatch(r"[a-f0-9]{64}", layout["layout_sha256"])
                        or not any(all(fit[field] == case[field] for field in image_identity)
                                   for fit in baseline[key[0]])):
                    raise ValueError(f"Missing matched timing, image or layout evidence at {path}")
            elif clock.get("status") == FIT_BUDGET_EXCEEDED:
                if (case["status"] != "timeout" or allocation["ExitCode"] != "124:0"
                        or seconds is None or not math.isfinite(seconds) or seconds <= fit_limit):
                    raise ValueError(f"Invalid above-budget fit at {path}")
                case.update(status=FIT_BUDGET_EXCEEDED, seconds=seconds)
            elif clock.get("status") == "fit_timeout":
                if (case["status"] != "timeout" or allocation["ExitCode"] != "124:0"
                        or not (path.parent / "fit.started").is_file()):
                    raise ValueError(f"Capped timeout lacks a timed fit at {path}")
            elif case["status"] == REPLICATION_SKIP:
                if allocation["State"] != "COMPLETED" or allocation["ExitCode"] != "0:0" or clock:
                    raise ValueError(f"Capped repetition skip conflicts with the allocation at {path}")
            else:
                case["status"] = "failed"
                case["prior_error"] = case["prior_error"] or clock.get("status", allocation["State"])
            known_jobs.add(job["slurm_job"])
            attempts.setdefault(key, []).append(case)
    return roots_by_name.keys()


def classify_failures(attempts, accounting_path, capped_runs=(), separate_process_timeouts=False):
    jobs = defaultdict(list)
    for row in rows(accounting_path, "|"):
        jobs[row["JobIDRaw"].partition(".")[0]].append(row)
    for cases in attempts.values():
        for case in cases:
            case["failure_reason"] = ""
            job = case["slurm_job"]
            records = jobs[job]
            allocation = next((row for row in records if row["JobIDRaw"] == job), None)
            if (case["status"] == "running_or_incomplete" and allocation is not None
                    and allocation["State"] in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY")):
                case["status"] = "failed"
            if case["status"] not in ("failed", "timeout", "killed_unclassified", "memory_limit"):
                continue
            if allocation is None:
                raise ValueError(f"Missing Slurm accounting for failed job {job}")
            states = {row["State"] for row in records}
            if "OUT_OF_MEMORY" in states:
                case["failure_reason"] = "memory_limit"
            elif ("TIMEOUT" in states and case["run"] not in capped_runs) or (case["status"] == "timeout" and
                    any(row["ExitCode"] == "124:0" for row in records)):
                if separate_process_timeouts and case["run"] not in capped_runs:
                    case.update(status=PROCESS_TIMEOUT, failure_reason=PROCESS_TIMEOUT)
                else:
                    case["failure_reason"] = "timeout"
            elif case["status"] in SCHEDULER_FAILURES:
                raise ValueError(f"Slurm does not corroborate the failure reason for {job}")
            else:
                case["failure_reason"] = "other"


def check_completion(directory, seeds, summary, attempts, accounting, memory_limit, fit_limit):
    allocations = {row["JobIDRaw"]: row for row in rows(accounting, "|")
                   if "." not in row["JobIDRaw"]}
    expected_memory = {f"{memory_limit}M", f"{memory_limit / 1024:.2f}G"}
    dispositions = []
    for seed in seeds:
        status = seed["status"]
        selected = next((case for case in attempts.get(grouping_key(seed), ())
                         if (case["run"], case["slurm_job"]) == (seed["selected_run"], seed["slurm_job"])), {})
        allocation = allocations.get(seed["slurm_job"], {})
        at_memory_limit = allocation.get("ReqMem") in expected_memory
        reason = selected.get("failure_reason")
        if status in ("pass", REPLICATION_SKIP):
            disposition = status
        elif at_memory_limit and (reason == "timeout" or status == FIT_BUDGET_EXCEEDED):
            disposition = "fit_time_limit"
        elif at_memory_limit and reason == "memory_limit":
            disposition = "memory_limit"
        else:
            disposition = "unresolved"
        dispositions.append({**seed, "completion_disposition": disposition,
                             "recorded_allocation": allocation.get("ReqMem", ""),
                             "required_memory_mib": memory_limit, "fit_limit_s": fit_limit})
    write_csv(directory / "completion-audit.csv", dispositions)
    unresolved = sum(row["completion_disposition"] == "unresolved" for row in dispositions)
    mismatches = sum(cell["status"] == "mismatched" for cell in summary)
    return unresolved, mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="*")
    parser.add_argument("--python-run", required=True,
                        help="Run directory name of the qualified Python harness.")
    parser.add_argument("--recall-audits", type=Path,
                        help="CSV with run, slurm_job, and independent_recall_at_30.")
    parser.add_argument("--validated-attempts", type=Path,
                        help="Replay a previously validated compact attempt table.")
    parser.add_argument("--slurm-accounting", type=Path,
                        help="Show timeouts and out-of-memory failures using pipe-delimited sacct records.")
    parser.add_argument("--scheduler-repetition-policy", type=Path,
                        help="Receipt for verified cancellations of pending repeats.")
    parser.add_argument("--export-validated-attempts", action="store_true",
                        help="Export compact metadata from finished attempts only.")
    parser.add_argument("--manuscript", action="store_true",
                        help="Write the LaTeX table and mark timed R workflows in the figures.")
    parser.add_argument("--memory-limit-mib", type=int,
                        help="Verified per-job Slurm memory allocation for the table caption.")
    parser.add_argument("--fit-limit-seconds", type=int,
                        help="Report historical fits above this timing eligibility limit separately.")
    parser.add_argument("--corrected-attempts", type=Path,
                        help="Audited three-seed matches from a separate corrected image.")
    parser.add_argument("--capped-retries", type=Path, action="append", default=[],
                        help="Separately audited retry run using the stated fit and memory budgets.")
    parser.add_argument("--separate-process-timeouts", action="store_true",
                        help="Distinguish historical whole-process timeouts from verified timed-fit timeouts.")
    parser.add_argument("--require-complete", action="store_true",
                        help="Reject a final table with unresolved seeds or mismatched fits.")
    args = parser.parse_args()
    if args.memory_limit_mib is not None and args.memory_limit_mib <= 0:
        parser.error("The documented memory allocation must be positive")
    if args.fit_limit_seconds is not None and args.fit_limit_seconds <= 0:
        parser.error("The timing eligibility limit must be positive")
    if args.corrected_attempts and not args.fit_limit_seconds:
        parser.error("Corrected fits require a stated timing eligibility limit")
    if args.capped_retries and not (args.slurm_accounting and args.fit_limit_seconds and args.memory_limit_mib):
        parser.error("Capped retries require Slurm accounting and both resource limits")
    if args.separate_process_timeouts and not args.slurm_accounting:
        parser.error("Separating process timeouts requires Slurm accounting")
    if args.require_complete and not (args.manuscript and args.separate_process_timeouts
                                      and args.fit_limit_seconds and args.memory_limit_mib
                                      and not args.export_validated_attempts):
        parser.error("The final table requires quantified resource limits and separated fit timeouts")
    if bool(args.runs) == bool(args.validated_attempts) or (
            args.validated_attempts and (args.recall_audits or args.export_validated_attempts)):
        parser.error("Provide run directories or a validated attempt table")
    plan_rows = rows(args.plan, "\t")
    plan = {grouping_key(row): row for row in plan_rows}
    if len(plan) != len(plan_rows):
        raise ValueError("Duplicate prespecified cases")
    recall = {}
    if args.recall_audits:
        for row in rows(args.recall_audits):
            key = (row["run"], row["slurm_job"])
            value = float(row["independent_recall_at_30"])
            if not 0 <= value <= 1 or key in recall:
                raise ValueError("Invalid or duplicate independent recall audit")
            recall[key] = value
    if args.validated_attempts:
        attempts = load_validated_attempts(args.validated_attempts, plan)
    else:
        attempts = collect_attempts(args.runs, plan, recall, args.export_validated_attempts)
    corrected_runs = (include_corrected_attempts(args.corrected_attempts, plan, attempts,
                                                args.fit_limit_seconds) if args.corrected_attempts else ())
    capped_runs = include_capped_retries(args.capped_retries, plan, attempts, recall,
                                        args.slurm_accounting, args.fit_limit_seconds,
                                        args.memory_limit_mib) if args.capped_retries else ()
    detailed_failures = args.slurm_accounting is not None
    if detailed_failures:
        classify_failures(attempts, args.slurm_accounting, capped_runs, args.separate_process_timeouts)
    skips = (read_repetition_dispositions(args.scheduler_repetition_policy, plan, attempts,
                                         args.python_run)
             if args.scheduler_repetition_policy else None)
    if args.fit_limit_seconds:
        for batch in attempts.values():
            for attempt in batch:
                if attempt["status"] in PASSING and attempt["seconds"] > args.fit_limit_seconds:
                    attempt["status"] = FIT_BUDGET_EXCEEDED
    seeds, summary = aggregate(plan, attempts, args.python_run, detailed_failures, skips,
                               budget_report=args.fit_limit_seconds is not None,
                               corrected_runs=corrected_runs, capped_runs=capped_runs,
                               separate_process_timeouts=args.separate_process_timeouts)
    attempt_rows = [row for batch in attempts.values() for row in batch]
    if args.export_validated_attempts:
        if not attempt_rows:
            raise ValueError("No finished attempts to export")
        args.output.mkdir()
        write_csv(args.output / "validated-attempts.csv", [
            {field: row[field] for field in COMPACT_FIELDS} for row in attempt_rows
        ])
        return

    args.output.mkdir()
    write_csv(args.output / "seed-cases.csv", seeds)
    write_csv(args.output / "method-cells.csv", summary)
    write_csv(args.output / "attempts.csv", attempt_rows)
    if args.require_complete:
        unresolved, mismatches = check_completion(args.output, seeds, summary, attempts,
                                                  args.slurm_accounting, args.memory_limit_mib,
                                                  args.fit_limit_seconds)
        if unresolved or mismatches:
            parser.exit(1, f"Table S2 is incomplete: {unresolved} unresolved seeds and "
                           f"{mismatches} mismatched method/data-set groups. "
                           "See completion-audit.csv.\n")
    datasets = tuple(dict.fromkeys(r["dataset"] for r in plan_rows))
    figures(args.output, datasets, summary, detailed_failures, manuscript=args.manuscript)
    if args.manuscript:
        latex_table(args.output, datasets, summary, args.memory_limit_mib, args.fit_limit_seconds)


if __name__ == "__main__":
    main()
