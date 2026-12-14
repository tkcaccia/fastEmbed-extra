"""Build a resident scaling table and figure from terminal Jobs receipts."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path


SCALING = (1, 2, 4, 8)
METHODS = ("knn", "pca", "tsne", "umap")
LIBRARIES = ("native", "nvidia")
TITLES = {"knn": "KNN", "pca": "PCA", "tsne": "t-SNE", "umap": "UMAP"}
LABELS = {"native": "fastEmbedR and faissR", "nvidia": "RAPIDS cuVS and cuML"}
COLORS = {"native": "#0066A1", "nvidia": "#9E4A13"}


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def resident_seconds(result, arm, method):
    seconds = result["fit_seconds"]
    if arm == "nvidia":
        if method in ("tsne", "umap"):
            seconds += result.get("graph_materialization_seconds", 0)
            seconds += result.get("initializer_load_seconds", 0)
        if method == "pca":
            seconds += result.get("input_distribution_seconds", 0)
            seconds += result.get("output_collection_seconds", 0)
    return seconds


def verified_layout(case, result, quality, terminal, method):
    if (not terminal.get("derived") and quality.get("all_finite") is True
            and quality.get("rows") == 50_000_000):
        return True
    digest = result.get("layout_sha256")
    audit = result.get("output_audit", {})
    complete_worker = (
        isinstance(digest, str) and len(digest) == 64
        and (result.get("finite_rows") == 50_000_000
             and result.get("coordinate_bytes") == 400_000_000
             or audit.get("rows") == 50_000_000 and audit.get("finite") is True)
    )
    if not complete_worker:
        return False
    if terminal.get("derived"):
        evidence = terminal.get("cell_evidence", {}).get(method, {})
        actual_hash = hashlib.sha256((case / "result.json").read_bytes()).hexdigest()
        return (evidence.get("row_audit") == "observed_worker_full_layout"
                and evidence.get("coordinate_sha256") == digest
                and evidence.get("result_sha256") == actual_hash)
    return True



def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_equal_digest(path, expected):
    if not expected or not path.is_file() or file_digest(path) != expected:
        raise ValueError(f"Receipt digest mismatch for {path}")


def verify_native_log(run, provider, terminal):
    proof = read_json(run / "native-log-proof.json")
    if (proof.get("schema") != "figure4/provider-log-replay/1"
            or provider.get("provider_stage") != "COMPLETED"
            or proof.get("provider_stage") != "COMPLETED"
            or not proof.get("provider_finished_at")
            or proof["provider_finished_at"] != provider.get("finished_at")
            or proof.get("job_id") != provider.get("job_id")
            or proof.get("archive_sha256") != provider.get("archive_sha256")
            or proof.get("cleanup_verified") is not True
            or terminal.get("cleanup_verified") is not True
            or terminal.get("status") != "pass"):
        raise ValueError(f"Native log is not bound to the provider terminal: {run}")
    require_equal_digest(run / "logged-terminal.json", proof.get("logged_terminal_sha256"))
    require_equal_digest(run / "native-provider-log.jsonl", proof.get("provider_log_sha256"))
    runtime_receipt = (run / "runtime.sha256").read_text().split()
    if not runtime_receipt or runtime_receipt[0] != proof.get("runtime_sha256"):
        raise ValueError(f"Native runtime digest disagrees with the log proof: {run}")
    return proof


def validate_cell_files(case, proof):
    require_equal_digest(case / "result.json", proof.get("result_sha256"))
    require_equal_digest(case / "attempt.json", proof.get("attempt_sha256"))


def native_logged_quality(run, case, method, result, proof):
    cell = proof.get("cell_evidence", {}).get(method, {})
    validate_cell_files(case, cell)
    if method == "knn":
        if (cell.get("row_audit") != "observed_full_knn_graph"
                or cell.get("exact_reference_receipt") is not True):
            raise ValueError(f"Missing full native KNN audit for {case}")
        return {}
    quality_path = (run / cell.get("quality_receipt", "")).resolve()
    if (quality_path.parent != case.resolve()
            or quality_path.name not in {"quality.json", "logged-quality.json"}
            or cell.get("row_audit") != "matched_logged_full_layout"):
        raise ValueError(f"Unbound native quality receipt for {case}")
    require_equal_digest(quality_path, cell.get("quality_receipt_sha256"))
    quality = read_json(quality_path)
    identifier = (50_000_000, 400_000_000, result.get("layout_sha256"))
    if (quality.get("all_finite") is not True or quality.get("dimensions") != 2
            or (quality.get("rows"), quality.get("bytes"), quality.get("sha256")) != identifier
            or (cell.get("rows"), cell.get("coordinate_bytes"),
                cell.get("coordinate_sha256")) != identifier):
        raise ValueError(f"Native independent layout evidence disagrees: {case}")
    return quality


def worker_scope_case(root, run, method, entry):
    job = entry["job_id"]
    donor = root / "attempts" / job
    proof_path = donor / "worker-scope-proof.json"
    if (run.name != "native-rtx-pro-6000-g1" or method not in {"pca", "tsne"}
            or not entry.get("evidence") == "worker_audited_partial_allocation"
            or root / entry.get("receipt", "") != proof_path):
        raise ValueError(f"Invalid worker-only scope for {run.name} {method}")
    require_equal_digest(proof_path, entry.get("receipt_sha256"))
    proof = read_json(proof_path)
    provider = read_json(donor / "provider.json")
    retry = read_json(run / "provider.json")
    join = read_json(run / "worker-scope-join.json")
    expected_join = {
        "schema": "figure4/worker-scope-join/1",
        "retry_job_id": retry.get("job_id"),
        "retry_archive_sha256": retry.get("archive_sha256"),
        "retry_runtime_sha256": (run / "runtime.sha256").read_text().split()[0],
        "donor_job_id": job,
        "donor_archive_sha256": provider.get("archive_sha256"),
        "donor_runtime_sha256": (donor / "runtime.sha256").read_text().split()[0],
        "donor_proof_sha256": entry.get("receipt_sha256"),
        "input_sha256": proof.get("input_sha256"),
        "matching_source_lock_sha256": proof.get("source_lock_sha256"),
        "donor_tsne_graph": proof.get("knn_graph"),
        "methods": ["pca", "tsne"],
        "allocation_cleanup_proof_available_for_donor": False,
    }
    if join != expected_join or join["donor_runtime_sha256"] != proof.get("runtime_sha256"):
        raise ValueError(f"Declared worker scope differs from the verified join for {job}")
    inputs = {read_json(item / "full/input.json").get("input_sha256") for item in (donor, run)}
    if (proof.get("schema") != "figure4/worker-scope-partial/1"
            or proof.get("job_id") != job or provider.get("job_id") != job
            or proof.get("provider_stage") != "ERROR" or provider.get("provider_stage") != "ERROR"
            or proof.get("archive_sha256") != provider.get("archive_sha256")
            or proof.get("provider_finished_at") != provider.get("finished_at")
            or provider.get("artifact_binding_verified") is not True
            or proof.get("worker_cleanup_verified") is not True
            or proof.get("final_cleanup_verified") is not False
            or not proof.get("input_sha256") or inputs != {proof["input_sha256"]}):
        raise ValueError(f"Worker-scope provider or input mismatch for {job} {method}")
    require_equal_digest(donor / "worker-provider-log.jsonl", proof.get("provider_log_sha256"))
    for directory in (donor, run):
        require_equal_digest(directory / "source-lock.tsv", proof.get("source_lock_sha256"))
    case = donor / "full" / f"native-{method}"
    cell = proof.get("cell_evidence", {}).get(method, {})
    validate_cell_files(case, cell)
    result = read_json(case / "result.json")
    if (cell.get("row_audit") != "observed_worker_full_layout"
            or cell.get("quality_available") is not False
            or (cell.get("rows"), cell.get("coordinate_bytes"), cell.get("dimensions"),
                cell.get("coordinate_sha256")) !=
                (50_000_000, 400_000_000, 2, result.get("layout_sha256"))):
        raise ValueError(f"Worker-only layout audit disagrees for {job} {method}")
    return case, provider

def measurement(arm, count, method, status, result, audit, quality, recall,
                provider, evidence=None):
    measured = status == "pass"
    return dict(
        hardware="rtx-pro-6000", implementation=arm, allocation=count,
        operation=method, status=status,
        actual_gpus=result.get("fit_gpu_count", result.get("gpu_count"))
        if measured else None,
        graph_build_gpus=result.get("graph_build_gpu_count") if measured else None,
        backend=result.get("actual_backend") if measured else None,
        time_s=resident_seconds(result, arm, method) if measured else None,
        recorded_fit_s=result.get("fit_seconds") if measured else None,
        worker_s=audit.get("process_seconds") if measured else None,
        peak_ram_gib=(audit["peak_group_ram_bytes"] / 2**30
                      if measured else None),
        peak_total_vram_gib=(audit["sampled_process_vram_sum_mib"] / 1024
                             if measured and audit.get("peak_device_vram_mib")
                             else None),
        peak_card_vram_gib=(max(audit["peak_device_vram_mib"].values()) / 1024
                            if measured and audit.get("peak_device_vram_mib")
                            else None),
        recall_at_30=recall.get("mean_recall") if measured else None,
        held_out_recall=recall.get("holdout_recall") if measured else None,
        trustworthiness=quality.get("trustworthiness") if measured else None,
        preserve_at_30=quality.get("preserve_at_30") if measured else None,
        terminal_evidence=(evidence or provider.get("terminal_evidence")) if measured
            or status == "cuda_capacity" else None,
        failure_reason=result.get("error") if status in {"failed", "cuda_capacity"} else None,
        job_id=provider.get("job_id"),
    )


def nvidia_tsne_measurement(root, original, entry, count):
    if count != 1 or not entry:
        status = "unsupported" if count != 1 else "pending"
        return measurement("nvidia", count, "tsne", status, {}, {}, {}, {}, {})
    job = entry["job_id"]
    if not re.fullmatch(r"[0-9a-f]{24}", job):
        raise ValueError("Invalid provider job identifier for the RTX t-SNE retry")
    retry = root / "attempts" / job
    proof_path = retry / "rtx-tsne-proof.json"
    if (root / entry.get("receipt", "") != proof_path
            or entry.get("evidence") != "source_bound_rtx_tsne_retry"):
        raise ValueError("Unbound RTX t-SNE retry")
    require_equal_digest(proof_path, entry.get("receipt_sha256"))
    proof = read_json(proof_path)
    join = read_json(original / "rtx-tsne-join.json")
    old = read_json(original / "provider.json")
    provider = read_json(retry / "provider.json")
    ready = entry["status"]
    if (ready not in {"pass", "cuda_memory_limit"}
            or proof.get("schema") != "figure4/rtx-tsne-proof/1"
            or join.get("schema") != "figure4/rtx-tsne-join/1"
            or provider.get("provider_terminal") is not True
            or provider.get("artifact_binding_verified") is not True
            or proof.get("cleanup_verified") is not True
            or proof.get("job_id") != job or provider.get("job_id") != job
            or join.get("retry_job_id") != job
            or join.get("original_job_id") != old.get("job_id")
            or join.get("original_archive_sha256") != old.get("archive_sha256")
            or join.get("retry_archive_sha256") != provider.get("archive_sha256")
            or proof.get("archive_sha256") != provider.get("archive_sha256")
            or proof.get("provider_finished_at") != provider.get("finished_at")
            or proof.get("provider_stage") != provider.get("provider_stage")
            or join.get("retry_proof_sha256") != entry["receipt_sha256"]
            or {proof.get("status"), join.get("status")} != {ready}
            or "RTX PRO 6000" not in join.get("gpu_model", "")):
        raise ValueError("The RTX t-SNE retry did not pass provider and source binding")
    for directory in (retry, original):
        require_equal_digest(directory / "source-lock.tsv", join.get("source_lock_sha256"))
        data = read_json(directory / "full/input.json")
        if (data.get("n"), data.get("input_sha256")) != (50_000_000, proof["input_sha256"]):
            raise ValueError("The RTX t-SNE retry input differs from the original input")
    require_equal_digest(retry / "rtx-tsne-provider-log.jsonl", proof.get("provider_log_sha256"))
    terminal_name = proof.get("terminal_receipt")
    if terminal_name not in {"terminal.json", "logged-terminal.json"}:
        raise ValueError("Invalid RTX t-SNE terminal file")
    terminal_path = retry / terminal_name
    require_equal_digest(terminal_path, proof.get("terminal_sha256"))
    terminal = read_json(terminal_path)
    cell = retry / "full/nvidia-tsne"
    evidence = proof["tsne"]
    require_equal_digest(cell / "result.json", evidence.get("result_sha256"))
    if evidence.get("attempt_sha256"):
        require_equal_digest(cell / "attempt.json", evidence["attempt_sha256"])
    result = read_json(cell / "result.json")
    audit = read_json(cell / "attempt.json")
    expected_status = "pass" if ready == "pass" else "failed"
    if (terminal.get("cleanup_verified") is not True
            or terminal.get("cases", {}).get("full", {}).get("nvidia") != {
                "knn": "pass", "tsne": expected_status}
            or (result.get("status"), result.get("rows"), result.get("gpu_count"),
                result.get("storage"), result.get("input_sha256")) != (
                expected_status, 50_000_000, 1, "resident", proof["input_sha256"])
            or result.get("worker_sha256") != join.get("worker_sha256")
            or join.get("worker_sha256") != proof.get("code_sha256", {}).get("nvidia/worker.py")):
        raise ValueError("Invalid terminal or worker extent for one-RTX t-SNE")
    if ready == "cuda_memory_limit":
        error = result.get("error", "")
        if (evidence.get("failure_reason") != error
                or evidence.get("timing_available") is not False
                or evidence.get("peak_memory_available") is not False
                or provider.get("provider_stage") != "ERROR"
                or not re.search(r"cudaErrorMemoryAllocation|out[ _]of[ _]memory", error, re.I)):
            raise ValueError("RTX t-SNE failure does not establish a CUDA allocation limit")
        return measurement("nvidia", 1, "tsne", "cuda_capacity", result, {}, {}, {},
                           provider, entry["evidence"])
    quality_name = evidence.get("quality_receipt")
    if quality_name not in {"quality.json", "logged-quality.json"}:
        raise ValueError("RTX t-SNE independently audited quality is missing")
    require_equal_digest(cell / quality_name, evidence.get("quality_receipt_sha256"))
    quality = read_json(cell / quality_name)
    if (audit.get("status") != "pass" or audit.get("cleanup_verified") is not True
            or not verified_layout(cell, result, quality, terminal, "tsne")
            or quality.get("sha256") != result.get("layout_sha256")):
        raise ValueError("The RTX t-SNE output is unverified")
    return measurement("nvidia", 1, "tsne", "pass", result, audit, quality, {},
                       provider, entry["evidence"])


def rows(root):
    collection = read_json(root / "collection.json").get("cases", {})
    for arm in LIBRARIES:
        for count in SCALING:
            run = root / f"{arm}-rtx-pro-6000-g{count}"
            protocol = read_json(run / "protocol.json")
            provider = read_json(run / "provider.json")
            recovered = (
                provider.get("terminal_receipt") == "recovered-terminal.json"
                and provider.get("terminal_evidence") == "provider_exit_recovery"
            )
            logged = (arm == "native" and provider.get("terminal_receipt") == "logged-terminal.json"
                      and provider.get("terminal_evidence") == "provider_log_replay")
            terminal_name = ("recovered-terminal.json" if recovered else
                             "logged-terminal.json" if logged else "terminal.json")
            terminal = read_json(run / terminal_name)
            log_proof = verify_native_log(run, provider, terminal) if logged else {}
            worker_entries = collection.get(run.name, {}).get("worker_scope_methods", {})
            for method in METHODS:
                if arm == "nvidia" and method == "tsne":
                    entry = collection.get(run.name, {}).get("tsne_retry", {})
                    yield nvidia_tsne_measurement(root, run, entry, count)
                    continue
                case = run / "full" / f"{arm}-{method}"
                entry = worker_entries.get(method, {})
                cell_provider = provider
                if entry:
                    if terminal.get("status") != "pass" or terminal.get("cleanup_verified") is not True:
                        raise ValueError(f"Replacement allocation did not pass: {run}")
                    case, cell_provider = worker_scope_case(root, run, method, entry)
                result = read_json(case / "result.json")
                audit = read_json(case / "attempt.json")
                quality = read_json(case / "quality.json")
                recall = read_json(case / "recall.json")
                if logged and not entry and method in log_proof.get("cell_evidence", {}):
                    quality = native_logged_quality(run, case, method, result, log_proof)
                states = terminal.get("cases", {}).get("full", {}).get(arm, {})
                provider_stage = str(provider.get("provider_stage", "")).upper()
                collection_state = str(provider.get("collection_state", ""))
                fallback = {
                    "SCHEDULING": "queued", "STARTING": "starting",
                    "RUNNING": "running", "CANCELED": "canceled",
                    "ERROR": "job_error", "COMPLETED": "missing_terminal",
                }.get(provider_stage, "pending")
                if "timeout" in collection_state or "timed_out" in collection_state:
                    fallback = "timeout"
                elif collection_state in ("not_submitted", "no_artifacts"):
                    fallback = collection_state
                status = states.get(method, fallback)
                if entry:
                    status = result.get("status", "audit_incomplete")
                measured = (
                    provider_stage in ("COMPLETED", "ERROR")
                    and provider.get("report_eligible") is True
                    and bool(provider.get("archive_sha256"))
                    and terminal.get("cleanup_verified") is True
                    and status == "pass"
                    and protocol.get("storage") == "resident"
                    and protocol.get("requested_gpu_count") == count
                    and result.get("rows") == 50_000_000
                    and result.get("storage") == "resident"
                    and audit.get("status") == "pass"
                    and audit.get("cleanup_verified") is True
                    and (recall.get("reference_rows") == 50_000_000 if method == "knn"
                         else verified_layout(case, result, quality, terminal, method))
                )
                if status == "pass" and not measured:
                    status = "audit_incomplete"
                yield measurement(arm, count, method, status, result, audit,
                                  quality, recall, cell_provider, entry.get("evidence"))


def render(records, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticks
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "xtick.labelsize": 11,
                         "ytick.labelsize": 11})

    metrics = (("time_s", "Time (s)"), ("peak_ram_gib", "Host RAM (GiB)"),
               ("peak_total_vram_gib", "Total VRAM (GiB)"),
               ("peak_card_vram_gib", "Card VRAM (GiB)"))
    rtx = [row for row in records if row["hardware"] == "rtx-pro-6000"]
    fig, axes = plt.subplots(len(metrics), len(METHODS), figsize=(11.5, 8.35),
                             sharey="row")
    for i, (metric, label) in enumerate(metrics):
        values = [row[metric] for row in rtx if row[metric] is not None and row[metric] > 0]
        if values:
            lower, upper = min(values) / 1.38, max(values) * 1.38
        else:
            lower, upper = .01, 10
        for j, method in enumerate(METHODS):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(TITLES[method])
                if method == "tsne":
                    status = next((row["status"] for row in rtx if row["operation"] == "tsne"
                                   and row["implementation"] == "nvidia"
                                   and row["allocation"] == 1), None)
                    annotation = {"cuda_capacity": "cuML: GPU memory limit",
                                  "pending": "cuML: 1 GPU pending"}.get(status)
                    if annotation:
                        ax.text(.96, .25, annotation, transform=ax.transAxes,
                                color=COLORS["nvidia"], ha="right", va="center", fontsize=10)
            if j == 0:
                ax.set_ylabel(label)
            for arm in LIBRARIES:
                series = [row for row in rtx if row["operation"] == method
                          and row["implementation"] == arm]
                if any(row[metric] is not None for row in series):
                    ax.plot([row["allocation"] for row in series],
                            [float("nan") if row[metric] is None else row[metric]
                             for row in series], "-o", color=COLORS[arm], markersize=4.6)
                if i == 0 and method in {"tsne", "umap"} and arm == "native":
                    one_card = next((row["time_s"] for row in series
                                     if row["allocation"] == 1), None)
                    if one_card is not None:
                        ax.annotate(f"{one_card:.1f} s", (1, one_card), xytext=(5, 7),
                                    textcoords="offset points", color=COLORS[arm],
                                    fontsize=10, weight="medium")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.23)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_ylim(lower, upper)
            ax.yaxis.set_major_locator(ticks.LogLocator(base=10, subs=(1, 2, 5), numticks=7))
            ax.yaxis.set_major_formatter(ticks.FuncFormatter(lambda value, pos: f"{value:g}"))
            ax.yaxis.set_minor_locator(ticks.NullLocator())
            ax.set_xticks(SCALING, [str(n) for n in SCALING] if i == len(metrics) - 1
                          else [""] * len(SCALING))
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color=COLORS[arm], label=LABELS[arm])
               for arm in LIBRARIES]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False)
    fig.supxlabel("Allocated RTX PRO 6000 GPUs", y=.061)
    fig.text(.5, .023, "Shared logarithmic scale within each row. "
             "cuML UMAP receives the cuVS KNN graph and runs on one GPU.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .085, 1, .945))
    fig.align_ylabels(axes[:, 0])
    for suffix in (".pdf", ".png"):
        fig.savefig(output.with_suffix(suffix), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = list(rows(args.results))
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    if any(row["time_s"] is not None for row in records):
        render(records, args.output)


if __name__ == "__main__":
    main()
