"""Collect and validate the source-locked Figure 2 and Figure 3 worker receipts."""

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
from statistics import median


SIZES = (1, 2, 5, 10, 20, 50)
ROWS = tuple(size * 1_000_000 for size in SIZES)
SEEDS = (42, 43, 44)
SYSTEMS = {"linux": ("Linux", "cuda"), "mac": ("Apple M3 Ultra", "metal")}
METHODS = ("tsne", "umap")
ROUTES = ("resident", "file_backed")
GIB = 2**30
CONTROLS = {"dimensions": 2, "k": 30, "perplexity": 10, "early": 250,
            "ordinary": 500, "epochs": 200, "graph_mode": "fuzzy"}
METRICS = ("time_s", "host_gib", "cuda_gib", "mac_footprint_gib", "ssd_gib",
           "trustworthiness", "preserve_at_30")
REQUIRED_PACKAGES = {"gpuinfo", "faissR", "fastEmbedR"}
DATA_ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError)
NATIVE_RAM_RELEASES = {"d6489386a9123960caca9f3171040eae0b594762"}
NATIVE_RAM_ERRORS = {
    "tsne": ("Error: Resident t-SNE affinities exceed the RAM budget; "
             "use a bounded file-backed fit or increase memory_limit when RAM permits."),
    "umap": ("Error: Resident UMAP graph construction exceeds the RAM budget; "
             "increase options(memory_limit=...) only when RAM permits, or use a file-backed graph."),
}
STATUS_GROUP = {"pending": "pending", "not_started": "pending", "active": "pending",
                "awaiting_terminal": "pending", "cleanup_pending": "pending",
                "hardware_limited": "resource_limit", "ram_cap": "memory_limit",
                "vram_cap": "memory_limit", "unified_memory_cap": "memory_limit",
                "skipped_one_hour_rule": "skipped",
                "dependency_blocked": "blocked", "device_busy": "blocked",
                "device_preempted": "blocked", "timeout": "timeout",
                "audit_failed": "failed", "worker_failed": "failed",
                "invalid_evidence": "invalid_evidence", "pass": "pass"}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    value = json.loads(path.read_bytes())
    need(isinstance(value, dict), f"Expected JSON object in {path.name}")
    return value


def hash_file(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def sealed(path, expected):
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == expected, f"{path.name} checksum mismatch")
    value = json.loads(raw)
    need(isinstance(value, dict), f"Expected JSON object in {path.name}")
    return value


def hex_digest(value, digits=64):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{digits}}}", value) is not None


def finite(number):
    return type(number) in (int, float) and math.isfinite(number)


def gib(byte_count):
    return byte_count / GIB if type(byte_count) is int and byte_count > 0 else None


def cell_keys(site):
    return itertools.product(("cpu", SYSTEMS[site][1]), ROUTES, METHODS)


def expected_cap(site, backend, route):
    if route == "resident":
        return None
    if site == "mac":
        return {"ram": 28 * GIB}
    return {"ram": 16 * GIB, **({"vram": 12 * GIB} if backend == "cuda" else {})}


def load_campaign(site, plan_path, root, *, allow_smoke=False):
    control = read(plan_path)
    smoke = control["smoke"]
    need(control["schema"] == "fer-workstation-figures-2-3-v1"
         and control["site"] == site and type(smoke) is bool and (allow_smoke or not smoke),
         "Unexpected Figure 2/3 campaign, site or smoke scope")
    datasets = control["datasets"]
    need(smoke or tuple(d["rows"] for d in datasets) == ROWS, "Wrong campaign input sizes")
    need(tuple(control["seeds"]) == ((42,) if smoke else SEEDS)
         and control["single_long_fit_threshold_s"] == 3600, "Wrong campaign replicate policy")
    package = control["package_main"]
    need(set(package) == REQUIRED_PACKAGES and all(hex_digest(v, 40) for v in package.values()),
         "Incomplete campaign package source lock")
    for dataset in datasets:
        rows = dataset["rows"]
        need(hex_digest(dataset["input_payload_sha256"])
             and dataset["input_payload_sha256"] == control["reference"]["prefix_payload_sha256"][str(rows)],
             "Dataset digest differs from the sealed input prefix")
        need(smoke or dataset["fit_controls"] == CONTROLS, "Unexpected production embedding settings")
        need(len(dataset["cells"]) == 8 and {c["id"] for c in dataset["cells"]} ==
             {f"{backend}-{route}-{method}" for backend, route, method in cell_keys(site)},
             "Unexpected campaign cell coverage")
        for c in dataset["cells"]:
            need(c["id"] == f"{c['backend']}-{c['route']}-{c['method']}"
                 and c["memory_policy"] == expected_cap(site, c["backend"], c["route"])
                 and c["workers"] == (8 if c["backend"] == "cpu" else 1),
                 "Unexpected campaign worker or storage policy")
    lock_path = root / "campaign-lock.json"
    if lock_path.is_file():
        lock = read(lock_path)
        source = dict(lock["package_source"])
        if smoke and source.get("fastEmbedR") == control["equivalent_scientific_head"]:
            source["fastEmbedR"] = package["fastEmbedR"]
        need(lock["plan_sha256"] == hash_file(plan_path) and source == package,
             "Run directory does not match its campaign plan or package source")
        need(set(lock["native_library_sha256"]) == REQUIRED_PACKAGES
             and all(hex_digest(v) for v in lock["native_library_sha256"].values())
             and lock["source_code_sha256"]
             and all(hex_digest(v) for v in lock["source_code_sha256"].values()),
             "Campaign executable lock is incomplete")
        return control, lock
    need(not root.exists() or not any(root.glob("n*/")), "Result directory has no campaign lock")
    return control, None


def passed_worker(receipt):
    return (receipt.get("status") == "pass" and receipt.get("cleanup_verified") is True
            and receipt.get("worker_started") is True and receipt.get("exit") == 0)


def matches_backend(actual, requested):
    if isinstance(actual, dict):
        # Distinguish optimizer evidence from named CPU support stages.
        optimizer = {key: value for key, value in actual.items()
                     if any(name in key.lower() for name in ("optim", "attraction", "repulsion"))}
        actual = list((optimizer or actual).values())
    names = [actual] if isinstance(actual, str) else actual
    if not isinstance(names, list) or not names or not all(isinstance(v, str) for v in names):
        return False
    tokens = {name for value in names for name in re.findall(r"[a-z0-9]+", value.lower())}
    return tokens.intersection({"cpu", "cuda", "metal"}) == {requested}


def graph_receipt(directory, dataset):
    rows = dataset["rows"]
    graph = read(directory / "graph-audit.json")
    recall = read(directory / "recall.json")
    knn = read(directory / "knn.json")
    need(graph["verified"] is True and graph["rows"] == rows and graph["rank"] == 30
         and graph["recall"] == recall and recall["full_reference_rows"] == rows
         and recall["rows"] == dataset["exact_knn_rows"],
         "Shared graph or exact reference scope differs")
    for phase in ("knn", "recall"):
        need(passed_worker(read(directory / f"{phase}-terminal.json")), f"{phase} audit did not pass")
    parts = graph["parts"]
    need(len(parts) == 2 and [Path(p["path"]).name for p in parts] ==
         ["knn.indices.u32", "knn.distances.f32"]
         and all(p["stat"][2] == rows * 120 and hex_digest(p["sha256"]) for p in parts),
         "Shared graph extents or part digests differ")
    policy = dataset["graph_policy"]
    value = recall["mean_recall"]
    hits = recall["hits"]
    need(finite(value) and 0 <= value <= 1
         and recall["target"] == policy["target_recall"]
         and len(hits) == len(recall["rows"]) == recall["query_count"]
         and len(hits) > 0
         and all(type(hit) is int and 0 <= hit <= 30 for hit in hits)
         and math.isclose(value, sum(hits) / (len(hits) * 30), rel_tol=1e-12)
         and matches_backend(knn["actual_backend"], policy["builder_backend"])
         and (not policy.get("require_cagra") or "cagra" in knn["method"].lower()),
         "Shared graph failed exact recall, KNN method or actual backend verification")
    return {"graph_parts_sha256": [p["sha256"] for p in parts], "graph_mean_recall": value,
            "graph_recall_target": recall["target"], "graph_recall_target_met": value >= recall["target"],
            "graph_knn_method": knn["method"], "graph_knn_builder": knn.get("builder")}


def fit_schedule(fit, controls):
    config = fit["settings"]
    if fit["method"] == "umap":
        return (config.get("n_epochs") == controls["epochs"]
                and config.get("graph_mode") == controls["graph_mode"]
                and config.get("resumed_from_epoch", 0) in (None, 0))
    return (config.get("early_exaggeration_iter") == controls["early"]
            and config.get("n_iter") == controls["ordinary"]
            and config.get("early_exaggeration_iter_actual", controls["early"]) == controls["early"]
            and config.get("n_iter_actual", controls["ordinary"]) == controls["ordinary"]
            and config.get("perplexity", controls["perplexity"] if fit["storage"] == "file_backed"
                           else None) == controls["perplexity"]
            and config.get("resumed_from_iteration", 0) in (None, 0))


def effective_workers(fit):
    metrics = fit["native_resources"] or {}
    settings = fit["settings"]
    need(isinstance(metrics, dict) and isinstance(settings, dict),
         "Native worker settings are invalid")
    values = {metrics.get("effective_cpu_workers"), metrics.get("n.cores_effective"),
              settings.get("n.cores_effective")} - {None}
    need(len(values) <= 1 and all(type(value) is int and value > 0 for value in values),
         "Effective CPU worker evidence is inconsistent")
    return next(iter(values), None)


def audited_resources(resources, row):
    rss = resources.get("timed_process_rss_bytes")
    whole = resources.get("process_rss_bytes")
    vram = resources.get("timed_cuda_vram_bytes")
    footprint = resources.get("worker_mac_physical_footprint_bytes")
    need(all(value is None or (type(value) is int and value >= 0)
             for value in (rss, whole, vram, footprint, resources.get("timed_ssd_bytes")))
         and (rss is None or whole is None or rss <= whole), "Invalid memory telemetry")
    monitor = {"ram_rss": (whole, "ram")}
    if row["backend"] == "cuda":
        monitor["cuda_vram"] = (vram, "vram")
    if row["site"] == "mac":
        monitor["unified_footprint"] = (footprint, "ram")
    caps = row["memory_policy"] or {}
    cap_samples = {}
    for scope, (value, key) in monitor.items():
        if key in caps:
            need(value is None or value <= caps[key], f"Measured {scope} exceeded declared cap")
            cap_samples[scope] = "observed_within_cap" if value else "unsampled"
    return {"host_gib": gib(rss), "cuda_gib": gib(vram) if row["backend"] == "cuda" else None,
            "mac_footprint_gib": gib(footprint) if row["site"] == "mac" else None,
            "ssd_gib": gib(resources.get("timed_ssd_bytes")), "cap_samples": cap_samples}


def verified_fit_plan(case, dataset, row):
    path = case / "fit-plan.json"
    plan = read(path)
    need(all(plan[k] == row[k] for k in ("backend", "method", "seed", "rows", "workers"))
         and plan["route"] == row["storage"] and plan["controls"] == dataset["fit_controls"]
         and plan["input_payload_sha256"] == row["input_payload_sha256"]
         and plan["memory_policy"] == row["memory_policy"]
         and plan["quality_rows"] == dataset["quality_rows"],
         "Fit plan differs from campaign row, input, settings, or quality scope")
    return path


def pass_metrics(case, terminal, dataset, row, graph_result, receipts_only):
    verified_fit_plan(case, dataset, row)
    fit = sealed(case / "fit.json", terminal["fit_sha256"])
    audit = sealed(case / "quality.json", terminal["audit_sha256"])
    worker = read(case / "fit-terminal.json")
    auditor = read(case / "audit-terminal.json")
    for prefix in ("fit", "audit"):
        path = case / f"{prefix}-terminal.json"
        expected = terminal.get(f"{prefix}_terminal_sha256")
        if expected is not None:
            need(hash_file(path) == expected, f"{prefix} worker receipt checksum mismatch")
    controls = dataset["fit_controls"]
    need(passed_worker(worker) and passed_worker(auditor),
         "Fit or audit worker did not finish with verified cleanup")
    need(all(fit[k] == row[k] for k in ("method", "seed", "storage"))
         and fit["requested_workers"] == row["workers"] and fit["requested_backend"] == row["backend"]
         and matches_backend(fit["actual_backend"], row["backend"]) and fit["knn_seconds"] == 0
         and finite(fit["fit_seconds"]) and fit["fit_seconds"] > 0 and fit_schedule(fit, controls),
         "Measured fit differs from campaign backend, timing scope or schedule")
    workers = effective_workers(fit)
    need(row["backend"] != "cpu" or workers == row["workers"],
         "CPU worker receipt does not confirm the configured effective worker count")
    need(all(terminal[key] == graph_result[key] for key in ("graph_parts_sha256", "graph_mean_recall")),
         "Fit used a different graph or recall audit")
    if "graph_recall_target" in terminal:
        need(terminal["graph_recall_target"] == graph_result["graph_recall_target"]
             and terminal["graph_recall_target_met"] is graph_result["graph_recall_target_met"],
             "Fit recall eligibility differs from the graph audit")
    else:
        need(graph_result["graph_mean_recall"] > graph_result["graph_recall_target"],
             "Legacy eligibility receipt requires recall above target")
    need(audit["rows"] == row["rows"] and audit["dimensions"] == controls["dimensions"]
         and audit["evaluation_rows"] == len(dataset["quality_rows"])
         and audit["reference"] == "within_sample_exact_euclidean"
         and all(finite(audit[k]) and 0 <= audit[k] <= 1
                 for k in ("trustworthiness", "preserve_at_30"))
         and len(audit["min"]) == len(audit["max"]) == controls["dimensions"]
         and all(finite(lo) and finite(hi) and lo <= hi for lo, hi in zip(audit["min"], audit["max"]))
         and audit["min"] != audit["max"], "Output quality receipt is incomplete")
    layout = case / "layout.f32"
    expected_bytes = row["rows"] * controls["dimensions"] * 4
    need(terminal["layout_bytes"] == expected_bytes and hex_digest(terminal["layout_sha256"])
         and Path(terminal["layout_path"]).name == layout.name, "Layout extent or seal is invalid")
    proof = "terminal receipt"
    if layout.exists():
        need(layout.is_file() and layout.stat().st_size == expected_bytes
             and hash_file(layout) == terminal["layout_sha256"], "Layout checksum or extent mismatch")
        proof = "locally rehashed"
    else:
        need(receipts_only, "Layout missing. A receipts-only export needs --receipts-only.")
    return {"time_s": fit["fit_seconds"], "actual_backend": fit["actual_backend"],
            "effective_cpu_workers": workers, **audited_resources(worker["resources"], row), **graph_result,
            "layout_sha256": terminal["layout_sha256"],
            "layout_verification": proof, "fit_sha256": terminal["fit_sha256"],
            "audit_sha256": terminal["audit_sha256"],
            "fit_terminal_sha256": hash_file(case / "fit-terminal.json"),
            "audit_terminal_sha256": hash_file(case / "audit-terminal.json"),
            **{key: audit[key] for key in ("trustworthiness", "preserve_at_30")},
            "coordinate_min": audit["min"], "coordinate_max": audit["max"]}


def verify_limit(status, terminal, case, row):
    if status == "hardware_limited":
        need(terminal["resource"] in {"host_RAM", "SSD", "VRAM"}, "Unidentified preflight resource")
        required = terminal.get("minimum_input_bytes", terminal.get("required_preflight_bytes"))
        available = terminal["available_bytes"]
        need(type(required) is int and type(available) is int and required > available >= 0,
             "Preflight receipt does not substantiate a resource limit")
        return "ssd_limit" if terminal["resource"] == "SSD" else "memory_limit"
    policy = row["memory_policy"]
    key, metric = {"ram_cap": ("ram", "process_rss_bytes"),
                   "vram_cap": ("vram", "timed_cuda_vram_bytes"),
                   "unified_memory_cap": ("ram", "worker_mac_physical_footprint_bytes")}[status]
    need(status != "unified_memory_cap" or row["site"] == "mac",
         "Unified-memory monitor receipt is restricted to Apple workers")
    receipt = read(case / "fit-terminal.json")
    need(receipt == terminal and receipt["cleanup_verified"] is True
         and receipt["worker_started"] is True and policy and key in policy
         and receipt["resources"][metric] > policy[key],
         "Monitor receipt does not substantiate a memory cap")
    return "memory_limit"


def native_ram_refusal(case, terminal, dataset, row):
    """Recognize only the pinned release's resident graph RAM preflight refusals."""
    if (row["storage"] != "resident" or row["memory_policy"] is not None
            or row["package_source"]["fastEmbedR"] not in NATIVE_RAM_RELEASES):
        return None
    log = case / "fit.log"
    if not log.is_file() or log.stat().st_size > 65536:
        return None
    body = log.read_bytes()
    lines = body.decode("utf-8", errors="replace").splitlines()
    expected = NATIVE_RAM_ERRORS[row["method"]]
    errors = [line for line in lines if line.startswith("Error")]
    if errors != [expected] or lines[-1] != "Execution halted":
        return None
    worker = case / "fit-terminal.json"
    need(read(worker) == terminal and terminal["exit"] == 1
         and terminal["worker_started"] is True and terminal["cleanup_verified"] is True
         and not any((case / name).exists() for name in
                     ("fit.json", "audit-terminal.json", "layout.f32", "private-scratch")),
         "Native RAM refusal lacks a consistent completed worker record")
    plan = verified_fit_plan(case, dataset, row)
    return {"status_group": "native_ram_limit", "fit_terminal_sha256": hash_file(worker),
            "native_refusal_log_sha256": hashlib.sha256(body).hexdigest(),
            "native_refusal_plan_sha256": hash_file(plan), "native_refusal": expected}


def seed_result(case, dataset, row, graph_directory, graph_cache, receipts_only):
    receipt_path = case / "terminal.json"
    row["receipt"] = str(receipt_path) if receipt_path.is_file() else None
    if not row["receipt"]:
        phase = "active" if (case / "timed.active").is_file() else (
            "awaiting_terminal" if case.is_dir() else "not_started")
        return {**row, "status": phase}
    try:
        terminal = read(receipt_path)
        status = terminal["status"]
        need(status in STATUS_GROUP, f"Unexpected terminal status {status}")
        row["detail"] = {k: terminal[k] for k in ("resource", "minimum_input_bytes",
                         "required_preflight_bytes", "available_bytes", "graph_mean_recall",
                         "resources", "cleanup_verified", "exit") if k in terminal}
        if status != "pass":
            if status in {"hardware_limited", "ram_cap", "vram_cap", "unified_memory_cap"}:
                row["status_group"] = verify_limit(status, terminal, case, row)
            if status == "worker_failed":
                refusal = native_ram_refusal(case, terminal, dataset, row)
                if refusal:
                    if not graph_cache:
                        graph_cache.append(graph_receipt(graph_directory, dataset))
                    row.update(refusal, **graph_cache[0])
            return {**row, "status": status}
        if (case / "private-scratch").exists():
            return {**row, "status": "cleanup_pending"}
        if not graph_cache:
            graph_cache.append(graph_receipt(graph_directory, dataset))
        return {**row, **pass_metrics(case, terminal, dataset, row, graph_cache[0], receipts_only),
                "status": "pass"}
    except DATA_ERRORS as error:
        return {**row, "status": "invalid_evidence", "error": str(error)}


def collect_campaign(site, plan_path, root, *, receipts_only=False, allow_smoke=False):
    control, lock = load_campaign(site, plan_path, root, allow_smoke=allow_smoke)
    for dataset in control["datasets"]:
        size_path = root / f"n{dataset['rows']}"
        cached_graph = []
        for cell in dataset["cells"]:
            for seed in control["seeds"]:
                row = {"site": site, "system": SYSTEMS[site][0], "rows": dataset["rows"],
                       "method": cell["method"], "storage": cell["route"],
                       "backend": cell["backend"], "seed": seed, "workers": cell["workers"],
                       "memory_policy": cell["memory_policy"], "is_smoke": control["smoke"],
                       "input_payload_sha256": dataset["input_payload_sha256"],
                       "package_source": lock["package_source"] if lock else control["package_main"]}
                if lock:
                    row.update({name: lock[name] for name in (
                        "plan_sha256", "native_library_sha256", "source_code_sha256")})
                case = size_path / f"{cell['id']}-s{seed}"
                yield seed_result(case, dataset, row, size_path / "graph", cached_graph, receipts_only)


def uncollected(site):
    for rows, (backend, storage, method), seed in itertools.product(ROWS, list(cell_keys(site)), SEEDS):
        yield {"site": site, "system": SYSTEMS[site][0], "rows": rows, "method": method,
               "storage": storage, "backend": backend, "seed": seed, "is_smoke": False,
               "memory_policy": expected_cap(site, backend, storage), "status": "pending"}


def aggregate(attempts):
    group_columns = ("site", "system", "rows", "method", "backend", "storage")
    groups = {}
    for row in attempts:
        need(not row["is_smoke"], "Smoke results may not enter the production figure")
        key = tuple(row[field] for field in group_columns)
        groups.setdefault(key, []).append(row)
    for key, evidence in sorted(groups.items()):
        ordered = sorted(evidence, key=lambda r: r["seed"])
        need(tuple(row["seed"] for row in ordered) == SEEDS, "Missing or duplicate planned seeds")
        statuses = [row["status"] for row in ordered]
        proofs = [row for row in ordered if row["status"] == "pass"]
        row = dict(zip(group_columns, key))
        row.update(pass_count=len(proofs), planned_count=3, seed_status="/".join(statuses),
                   pending_count=sum(STATUS_GROUP[state] == "pending" for state in statuses))
        if len(proofs) == 3:
            row["status"] = "measured"
        elif statuses == ["pass", "skipped_one_hour_rule", "skipped_one_hour_rule"]:
            row["status"] = "single_long" if proofs[0]["time_s"] > 3600 else "invalid_evidence"
        elif "skipped_one_hour_rule" in statuses and not (
                ordered[0]["status"] == "pass" and ordered[0]["time_s"] > 3600):
            row["status"] = "invalid_evidence"
        else:
            severity = ("invalid_evidence", "failed", "timeout", "memory_limit", "ssd_limit",
                        "native_ram_limit",
                        "resource_limit", "blocked", "pending")
            categories = {e.get("status_group", STATUS_GROUP[e["status"]]) for e in ordered}
            row["status"] = next(state for state in severity if state in categories)
        measured = row["status"] in {"measured", "single_long"}
        if measured:
            for key in ("graph_mean_recall", "graph_recall_target", "graph_recall_target_met",
                        "graph_knn_method", "graph_knn_builder"):
                row[key] = proofs[0].get(key)
        for metric in METRICS:
            values = [fit[metric] for fit in proofs if fit.get(metric) is not None]
            row[f"{metric}_n"] = len(values)
            if measured and len(values) == len(proofs):
                row[metric] = median(values)
                row[f"{metric}_min"] = min(values)
                row[f"{metric}_max"] = max(values)
        yield row


def write_csv(path, records):
    records = list(records)
    keys = list(dict.fromkeys(key for row in records for key in row))
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in records:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})
