"""Combine audited native fits, one fresh RAPIDS job and published cuVS KNN.

python3 -B import_rapids.py --native native.csv --rapids RETRIEVED --output current.csv

The native CSV must come from import_receipts.py. The fresh cuVS search gates
both new fits, but the KNN series retains the four published measurements on
one common measurement protocol. No historical layout or time enters a fit.
For the one- and two-card study, pass --pair and supply only those allocations.
"""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import re
import tarfile

import import_receipts as native
from import_receipts import (FIELDS, HARDWARE, START, N, D, K, audit, expect, load,
                             positive, require, sha)
import rapids

ARCHIVE = Path(__file__).resolve().parents[1]/"resident-paired-20261211/figure4-resident-rtx.csv"
PUBLISHED = "7e062242a080a4f1b93b8cafa1255593678729c9b8058c3db42f6843497e7557"
CARDS = (1, 2, 4, 8)
METRICS = ("time_s", "peak_ram_gib", "peak_total_vram_gib", "peak_card_vram_gib")
CUDA_OOM = re.compile(r"\b(cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY|"
                      r"CUDA(?: error)?[: ]+out of memory)\b", re.I)


def controls():
    require(sha256(ARCHIVE.read_bytes()).hexdigest() == PUBLISHED,
            "Published Figure 6 ledger changed")
    with ARCHIVE.open(newline="") as stream:
        entries = [r for r in csv.DictReader(stream)
                   if r["implementation"] == "nvidia" and r["operation"] == "knn"]
    require([int(r["allocation"]) for r in entries] == list(CARDS), "Missing cuVS control")
    for r in entries:
        expect(r, hardware=HARDWARE, actual_gpus=r["allocation"], status="pass",
               backend="cuda_cuvs_all_neighbors_nn_descent", terminal_evidence="provider_exit_recovery")
        require(min(float(r[key]) for key in ("recall_at_30","held_out_recall")) > .99,
                "Published cuVS recall did not pass")
        yield dict(operation="knn", allocation=r["allocation"], status="pass",
                   source_date="2026-12-11", source_job=r["job_id"], initialization="none",
                   memory_scope="lifetime_process_group_rss", **{k:r[k] for k in METRICS})


def terminal(records, job, fits, log):
    # Preserve confirmed failure outcomes separately from completed measurements.
    # A missing result, timeout or unrelated worker failure is never classified
    # as either a capacity failure or a nonfinite layout.
    failed = {op for op in ("tsne","umap") if fits[op]["status"] == "failed"}
    expect(job, flavor=HARDWARE, status="ERROR" if failed else "COMPLETED")
    expect(load(records/"fit/complete.json"), passed=not failed,
           stages={op:"failed" if op in failed else "pass" for op in START})
    status = load(records/"publication-status.json")
    expect(status, worker_returncode=int(bool(failed)), effective_exit=int(bool(failed)))
    require(set(status["missing"]) <= {op+"-quality.json" for op in failed},
            "Missing required receipts")
    errors = [line for line in log if line.startswith("FAILED ")]
    require(len(errors)==len(failed), "Unexpected worker error")
    for op in failed:
        fit=fits[op]
        messages=[line for line in errors if line.startswith(f"FAILED {op} ")]
        require(len(messages)==1 and "seconds" not in fit and "host_output_bytes" not in fit
                and not (records/(op+"-quality.json")).exists() and fit["error_type"],
                "Contradictory failure evidence")
        if op=="tsne":
            require(CUDA_OOM.search(fit["error"]) and CUDA_OOM.search(messages[0]),
                    "t-SNE error is not a confirmed CUDA allocation failure")
        else:
            reason="nonfinite coordinate in the full layout"
            require(fit["error_type"]=="ValueError" and fit["error"]==reason and
                    messages[0] == f"FAILED umap ValueError('{reason}')",
                    "UMAP result is not a confirmed nonfinite layout")
    return failed


def one_gpu(directory):
    records = directory/"records"
    native.archive_check(directory, records)
    job = load(directory/"job-status.json")
    fits = {k:load(records/"fit"/(k+".json")) for k in START}
    log = (records/"monitor/worker.log").read_text().splitlines()
    failed = terminal(records, job, fits, log)
    cards, cpus = native.monitored_devices(records, job, 1)
    execution = load(records/"fit/execution.json")
    expect(execution, versions=rapids.VERSIONS, gpu_count=1, storage="resident", rows=N,
           features=D, k=K, seed=42, input_sha256=audit.PREFIX, initialization="package-native",
           cpu_affinity=cpus, device=cards[0][1])
    require(execution["versions"]["cuvs"] == execution["versions"]["cuml"] == "26.12.00",
            "RAPIDS controls must match the published version")
    begin, finish = (datetime.fromisoformat(job[k].replace("Z","+00:00"))
                     for k in ("started","finished"))
    require(begin.tzinfo and finish.tzinfo, "Missing provider timezone")
    date = begin.astimezone(timezone.utc).date().isoformat()
    require(date > "2026-12-11", "Historical embedding job")
    peaks = native.resources(records, log, [int(cards[0][3])], begin.timestamp(),
                             finish.timestamp(), ("knn","umap","tsne"), failed=failed)
    meta, ref = audit.historical(audit.asset("input-receipt.json"), audit.asset("exact-50m.csv"))
    graph, recall = native.input_metadata(records, meta, sorted(ref))
    native.check_recall(graph, recall)
    expect(graph, rows=N, index_base=0, self_position=0, bytes=N*31*12, **recall)
    hashes = graph["graph_sha256"]
    require(len(hashes) == 2 and all(map(sha,hashes)), "Missing cuVS graph hashes")
    expect(fits["knn"], implementation="cuVS all_neighbors", status="pass",
           controls=dict(algo="nn_descent", metric="euclidean", width=31,
                         **rapids.BUILD, **rapids.CLUSTERS),
           timing_scope="Public build with host output and synchronization")
    result = []
    for op, fit in fits.items():
        wall, rss, total, card = peaks[op]
        expect(fit, method=op, gpu_count=1)
        require(positive(fit["attempt_seconds"]) and abs(fit["attempt_seconds"]-wall) <= .1,
                f"Invalid {op} interval")
        if op not in failed:
            expect(fit, status="pass", seconds=fit["attempt_seconds"])
        if op == "knn":
            continue
        expect(fit, implementation="cuML", controls=rapids.parameters(op,N),
               initialization="package-native", knn_included=False, graph_sha256=hashes,
               host_input_bytes=N*D*4, host_graph_bytes=graph["bytes"],
               timing_scope="Public constructor and fit_transform through host return and synchronization")
        row = dict(allocation=1, operation=op, source_job=job["id"], source_date=date,
                   initialization=START[op], memory_scope="stage_worker_rss")
        if op in failed:
            row.update(status="cuda_capacity" if op=="tsne" else "nonfinite_layout")
        else:
            expect(fit, host_output_bytes=N*8)
            if op == "umap":
                expect(fit, requested_epochs=200)
            else:
                require(fit["reported_iteration"] in (749,750), "Incomplete t-SNE schedule")
            native.quality(records, op, meta)
            row.update(status="pass", time_s=fit["seconds"], peak_ram_gib=rss,
                       peak_total_vram_gib=total, peak_card_vram_gib=card)
        result.append(row)
    return result


def combine(path, directory, *, pair=False):
    allocations = CARDS[:2] if pair else CARDS
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        require(tuple(reader.fieldnames) == FIELDS, "Use the native importer CSV")
        rows = list(reader)
    expected = {(n,k) for n in allocations for k in START}
    require(len(rows) == len(expected) and
            {(int(r["allocation"]),r["operation"]) for r in rows} == expected,
            "Missing, unexpected or duplicated native results")
    date = rows[0]["run_date"]
    for row in rows:
        expect(row, hardware=HARDWARE, implementation="native", cohort="current",
               initialization=START[row["operation"]], status="pass",
               memory_scope="stage_worker_rss", run_date=date)
        require(row["source_job"] and row["source_date"] >= date > "2026-12-11"
                and all(positive(float(row[k])) for k in METRICS), "Invalid native measurement")
    other = [r for r in controls() if int(r["allocation"]) in allocations]
    other += one_gpu(directory)
    for count in allocations[1:]:
        other.extend([dict(allocation=count, operation="tsne", status="unsupported"),
                      dict(allocation=count, operation="umap", status="single_gpu_only")])
    for row in other:
        row.update(hardware=HARDWARE, implementation="nvidia", cohort="current", run_date=date)
    return rows+other


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native","rapids","output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--pair", action="store_true", help="Require only 1 and 2 GPUs")
    args = parser.parse_args()
    try:
        rows = combine(args.native, args.rapids, pair=args.pair)
        with args.output.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
            tarfile.TarError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
