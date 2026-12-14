"""Audit a terminal Ada sweep and create the resident t-SNE and UMAP tables."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import importlib.util
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SWEEP = HERE.parent

PREPARED = "1bab31d9d9d75f24ca486760955daf135d06daa13c0975b35a25781955239828"
CONTROLS = "ae82a4364eb46203995f5c12d316605a681b7e986e80afd4e7b9a0ac7775acf6"
IMAGE = "15b600745f2ed6faba08ac0ade385ba718c54c4480e99d8bc2eefb75e2eade50"
CASES = "75f2a7b6c08c672859fc3374d409947ff0105dd491ce07e456f28e714e0ff2a6"
SOURCE = {"gpuinfo": "a1122acf1cdf59c2fb2e19283353f3231d85bde3",
          "faissR": "2952e37af1003c66161347ef44d47ca186b30502",
          "fastEmbedR": "89a71f66d97606fc51765e4e8da7cf7b7aac9495"}
CODE = {
    "ada_accounting.py": "50624dae1e04e2a957bb408bcbdb724bcaf62f80f2bece88e3ea1b2991004f19",
    "summarize-ada-sweep.py": "a2f825efeed913db7e05a4f88f6fd3d3f82975bd57696fa8a715353884157805",
    "audit_workers.py": "a8fc3fdfa7cc866ec4882ba22c0de6b36ad3cbf7b4afadeb78c5d48f59afed7a",
}
CODE_PATHS = {name: SWEEP / name for name in ("ada_accounting.py", "summarize-ada-sweep.py")}
CODE_PATHS["audit_workers.py"] = HERE / "audit_workers.py"
if any(sha256(CODE_PATHS[name].read_bytes()).hexdigest() != sha for name, sha in CODE.items()):
    raise ValueError("The reviewed worker/accounting/summarizer code changed")

sys.path.insert(0, str(SWEEP))
from ada_accounting import accounting_rows, case_tasks, read_submissions
from audit_workers import read_case_receipts

summary_spec = importlib.util.spec_from_file_location(
    "ada_summary", CODE_PATHS["summarize-ada-sweep.py"])
summary = importlib.util.module_from_spec(summary_spec)
summary_spec.loader.exec_module(summary)

WIDTHS = summary.WORKERS
METHODS = summary.METHODS
SEEDS = summary.SEEDS
EXPECTED = set(product(WIDTHS, METHODS, SEEDS))
PROVENANCE = Counter(original=7, alternative=3, rebuild=2)
VALID_TERMINALS = {
    "COMPLETED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "FAILED", "NODE_FAIL",
    "BOOT_FAIL", "DEADLINE", "PREEMPTED", "REVOKED",
}
SKIP = "not_run_replication_policy"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 16 << 20,
            f"Missing or oversized compact receipt: {path}")
    return sha256(path.read_bytes()).hexdigest()


def rows(path, separator):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter=separator))


def verify_manifest(seal):
    verified = {}
    for line in seal.read_text().splitlines():
        sha, filename = line.split()
        require(Path(filename).name == filename and filename not in verified
                and digest(seal.parent / filename) == sha, f"Manifest mismatch: {filename}")
        verified[filename] = sha
    return verified


def inputs_and_allocations(controls, run, prepared, frozen_controls):
    require(digest(controls / "PREPARED.sha256") == prepared
            and digest(controls / "controls.sha256") == frozen_controls,
            "The final Ada graph preparation/controls seal differs")
    prep = verify_manifest(controls / "PREPARED.sha256")
    registered = verify_manifest(controls / "controls.sha256")
    for name in ("inputs.tsv", "verified-inputs.json", "source-lock.tsv", "terminal.tsv"):
        require(prep[name] == registered[name], f"Prepared controls disagree: {name}")
    require(registered["cases.tsv"] == CASES, "Unexpected planned allocation matrix")
    require((controls / "terminal.tsv").read_text().split() == ["1758350", "verified", "0"],
            "Missing exact graph preparation terminal")
    lock = run / "source-lock.tsv"
    require(digest(lock) == prep["source-lock.tsv"]
            and dict(line.split() for line in lock.read_text().splitlines()) == SOURCE,
            "Published runtime source does not match the prepared graph registry")
    registry = json.loads((controls / "verified-inputs.json").read_bytes())
    lineage = registry["datasets"]
    inputs = rows(controls / "inputs.tsv", "\t")
    require(registry["job"] == "1758350" and registry["rank"] == 30
            and registry["source"] == SOURCE and len(inputs) == len(lineage) == 12
            and len({r["dataset"] for r in inputs}) == 12
            and Counter(entry["kind"] for entry in lineage) == PROVENANCE,
            "Unexpected audited Ada graph/input registry")
    fields = ("dataset", "display", "rows", "features", "input", "input_sha256",
              "graph", "graph_manifest_sha256", "knn_bytes", "knn_rds_sha256")
    for row, entry in zip(inputs, lineage):
        require(all(row[key] == str(entry[key]) for key in fields),
                f"Graph ledger differs from prepared feature/graph metadata: {row['dataset']}")
    plan = rows(controls / "cases.tsv", "\t")
    allocations = {(row["dataset"], int(row["bound_cores"])): int(row["allocated_cpus"])
                   for row in plan}
    require(len(plan) == len(allocations) == 108 and
            set(allocations) == set(product((r["dataset"] for r in inputs), WIDTHS)),
            "Expected the 12 data sets across all nine binding counts")
    return list(zip(inputs, lineage)), allocations


def collect(controls, run, *, prepared=PREPARED, frozen_controls=CONTROLS):
    catalog, allocations = inputs_and_allocations(controls, run, prepared, frozen_controls)
    runtime = summary.read_runtime_identity(run)
    submission = run / "submission.tsv"
    ledger = read_submissions(submission)
    submitted = {(data, cores, slots) for data, cores, slots in ledger.values()}
    require(len(ledger) == len(submitted) == 216 and
            submitted == {(*case, slots) for case in allocations
                          for slots in ((0, 3), (1, 2, 4, 5))},
            "A publication sweep requires both dispatched arrays for all 108 groups")
    audit_receipt = {"prepared_sha256": prepared, "controls_sha256": frozen_controls,
                     "submission_sha256": digest(submission),
                     "runtime": runtime, "accounting_sha256": {}}
    cells, groups, worker_audit = [], [], []
    for source, _ in catalog:
        dataset = source["dataset"]
        base = run / dataset
        accounting = base / "slurm-raw.tsv"
        audit_receipt["accounting_sha256"][dataset] = digest(accounting)
        items = list(accounting_rows(accounting.read_text()))
        tasks = case_tasks(items, ledger, dataset)
        require(set(tasks) == EXPECTED, f"Missing planned Slurm terminal identity: {dataset}")
        jobs = {raw: (state, code, int(cores)) for raw, _, state, code, cores, *_ in items
                if raw.isdigit()}
        selected = []
        for cores, method, seed in product(WIDTHS, METHODS, SEEDS):
            scheduler = tasks[cores, method, seed]
            state = scheduler["state"].split()[0]
            require(state in VALID_TERMINALS,
                    f"Publication requires terminal Slurm work: {dataset}/{scheduler['job']}")
            row = summary.read_case(base, jobs, dataset, cores, method, seed, runtime,
                call_rss=True, native_workers=True, scheduler=scheduler)
            if state == "COMPLETED":
                require(row["status"] in ("pass", SKIP) and scheduler["exit_code"] == "0:0",
                        f"Successful Slurm task lacks its closed application receipt: {dataset}/{row['case']}")
            cohort = {"dataset": dataset, "method": method, "seed": seed, "bound_cores": cores,
                      "scheduler_job": scheduler["job"], "status": row["status"]}
            if row["status"] == "pass":
                require(row["allocated_cores"] is not None and row["worker_peak_rss_kib"] is not None
                        and float(row["rss_through_call_kib"]) > 0
                        and row["image_sha256"] == IMAGE,
                        f"Missing measured CPU allocation or RSS, or wrong base image: {dataset}/{row['case']}")
                proof = read_case_receipts(base / row["case"],
                    {key: str(value) for key, value in row.items()}, source, cores,
                    method, seed, allocations[dataset, cores],
                    runtime["source_lock_sha256"], runtime["runtime_overlay_sha256"])
                cohort.update(proof)
                cohort["status"] = row["status"]
            elif row["status"] == SKIP:
                policy = base / row["case"] / "replication-policy.json"
                cohort["policy_sha256"] = digest(policy)
            worker_audit.append(cohort)
            selected.append(row)
        # A repeat-policy receipt is only usable with its matched passing seed-42 job.
        for row in selected:
            if row["status"] != SKIP:
                continue
            matching = [v for v in selected if v["method"] == row["method"]
                        and v["workers"] == row["workers"] and v["seed"] == 42]
            require(len(matching) == 1 and matching[0]["status"] == "pass"
                    and matching[0]["call_seconds"] > 3600,
                    f"Unmatched one-hour repetition rule: {dataset}/{row['case']}")
        groups.extend(summary.summarize(selected))
        cells.extend(selected)
    require(len(cells) == len(worker_audit) == 648 and len(groups) == 216,
            "The publication matrices must cover every declared seed and binding")
    return catalog, cells, groups, worker_audit, audit_receipt


def tex(text):
    escaped = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
               "{": r"\{", "}": r"\}", "\\": r"\textbackslash{}",
               "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
    return "".join(escaped.get(character, character) for character in text)


def mark(number, row, places):
    if row["status"] == "incomplete":
        return r"--${}^{\ddagger}$"
    require(number is not None and math.isfinite(number) and number > 0, "Invalid printed metric")
    labels = []
    if row["status"] == "single_repetition":
        labels.append(r"\dagger")
    if row["native_host_workers"] < row["workers"]:
        labels.append(r"\ast")
    marker = "${}^{" + ",".join(labels) + "}$" if labels else ""
    return f"{number:.{places}f}{marker}"


def panel(title, catalog, groups, method, key, *, scale=1, places=3):
    lines = ["{\\bfseries " + title + r"}\par\smallskip", r"\begin{tabular}{lrrrrrrrrr}",
             r"\toprule", "Data set & " + " & ".join(map(str, WIDTHS)) + r" \\", r"\midrule"]
    by = {(g["dataset"], g["workers"]): g for g in groups if g["method"] == method}
    for row, _ in catalog:
        values = []
        for cores in WIDTHS:
            record = by[row["dataset"], cores]
            value = record[key]
            values.append(mark(value / scale if value is not None else None, record, places))
        lines.append(" & ".join([tex(row["display"]), *values]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def unavailable(seeds):
    failed = [f"{row['seed']}:{row['status']}" for row in seeds if row["status"] != "pass"]
    if failed:
        return ", ".join(failed)
    return "Three fits closed with differing CPU model or native execution identity"


def publish(output, catalog, cells, groups, worker_audit, provenance):
    require(not os.path.lexists(output), f"Fresh publication output directory required: {output}")
    output = output.resolve()
    with TemporaryDirectory(prefix=".ada-verified-", dir=output.parent) as workspace:
        result = Path(workspace) / "result"
        result.mkdir()
        for method, table in (("tsne", "supplement-s9.tex"), ("umap", "supplement-s10.tex")):
            seconds = panel("Elapsed time (s)", catalog, groups, method, "reported_call_seconds")
            memory = panel("Host peak RSS (GiB)", catalog, groups, method,
                           "reported_rss_through_call_kib", scale=2**20, places=2)
            (result / table).write_text(seconds + r"\par\medskip" + "\n" + memory)
        annotate = []
        for group in groups:
            key = (group["dataset"], group["method"], group["workers"])
            related = [x for x in cells if (x["dataset"], x["method"], x["workers"]) == key]
            annotate.append(dict(group, disposition=unavailable(related)
                            if group["status"] == "incomplete" else group["status"]))
        summary.save_csv(result / "cells.csv", cells)
        summary.save_csv(result / "medians-and-dispositions.csv", annotate)
        (result / "native-worker-audit.json").write_text(json.dumps(worker_audit, indent=2) + "\n")
        (result / "caption-notes.tex").write_text(
            r"Values are medians of three seeds. \(\dagger\) marks a single verified fit under the one-hour repetition rule. "
            r"\(\ast\) marks fewer effective optimizer workers than bound physical cores. "
            r"\(\ddagger\) marks a binding without a matched timing estimate. "
            "Peak RSS is the process high-water mark at fit return, including already loaded resident data. "
            "The clock starts at saved-neighbor access and excludes KNN search.\n"
        )
        evidence = dict(provenance, result_kind="terminal Ada resident CPU cohort",
            terminal_cases=len(cells), groups=len(groups),
            group_dispositions=dict(Counter(x["status"] for x in groups)),
            cpu_models=sorted({x["cpu_model"] for x in cells if x["status"] == "pass"}),
            graph_catalog=[{k:entry.get(k) for k in ("dataset","kind","knn_rds_sha256",
                           "previous_knn_rds_sha256","mean_recall","graph_producer")}
                           for _,entry in catalog],
            sources=SOURCE, accounting_and_summary_tools=CODE)
        (result / "publication-audit.json").write_text(json.dumps(evidence, indent=2) + "\n")
        with (result / "SHA256SUMS").open("x") as manifest:
            for path in sorted(result.iterdir()):
                if path.name != "SHA256SUMS":
                    manifest.write(f"{digest(path)}  {path.name}\n")
        result.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controls", "run", "output"):
        parser.add_argument(name, type=Path)
    p = parser.parse_args()
    publish(p.output, *collect(p.controls, p.run))


if __name__ == "__main__":
    main()
