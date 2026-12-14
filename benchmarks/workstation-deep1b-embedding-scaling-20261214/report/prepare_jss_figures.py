"""Stage a JSS source overlay after both Deep1B workstation campaigns finish."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import importlib.util
from itertools import product
import json
import math
from pathlib import Path
import re
from shutil import copy2
import tempfile


HERE = Path(__file__).resolve().parent
REPLAY = HERE / "replay-workstation-figures.py"
spec = importlib.util.spec_from_file_location("replay_final", REPLAY)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
need, digest = replay.need, replay.digest
SEEDS = (42, 43, 44)
SIZES = tuple(n * 1_000_000 for n in (1, 2, 5, 10, 20, 50))
PEERS = {"linux": "cuda", "mac": "metal"}
METHODS = ("tsne", "umap")
ROUTES = ("resident", "file_backed")
MEASURED, CENSORED = replay.MEASURED, replay.CENSORED
ATTEMPT_COLUMNS = (
    "site", "system", "rows", "method", "storage", "backend", "seed", "workers",
    "effective_cpu_workers", "status", "status_group", "detail", "actual_backend",
    "memory_policy", "cap_samples", "time_s", "host_gib", "cuda_gib",
    "mac_footprint_gib", "ssd_gib", "trustworthiness", "preserve_at_30",
    "input_payload_sha256", "package_source", "plan_sha256",
    "graph_parts_sha256", "graph_mean_recall", "graph_recall_target",
    "graph_recall_target_met", "graph_knn_method", "graph_knn_builder",
    "layout_sha256", "layout_verification", "fit_sha256", "audit_sha256",
    "fit_terminal_sha256", "audit_terminal_sha256", "timeout_worker_elapsed_s",
    "native_refusal_log_sha256", "native_refusal_plan_sha256", "native_refusal",
)


def key(row):
    return tuple(row[field] for field in ("site", "rows", "method", "backend", "storage"))


def positive(number):
    return type(number) in (int, float) and math.isfinite(number) and number > 0


def verify_terminal_limit(row):
    status = row["status"]
    if status == "timeout":
        receipt = Path(row["receipt"])
        outcome = json.loads(receipt.read_text())
        fit_terminal = receipt.with_name("fit-terminal.json")
        worker = json.loads(fit_terminal.read_text())
        elapsed = worker.get("elapsed_worker_s")
        need(outcome == worker and worker["status"] == "timeout"
             and worker.get("worker_started") is True and worker.get("cleanup_verified") is True
             and positive(elapsed) and elapsed >= 8 * 3600,
             "A timeout lacks its verified eight-hour workstation worker receipt")
        row["fit_terminal_sha256"] = digest(fit_terminal)
        row["timeout_worker_elapsed_s"] = elapsed
    if status in {"hardware_limited", "ram_cap", "vram_cap", "unified_memory_cap"}:
        need(row.get("status_group") in {"memory_limit", "ssd_limit"},
             "A capacity limit lacks its validated resource class")


def eligibility(attempts, cells):
    expected = {(site, size, method, backend, route)
                for site, peer in PEERS.items()
                for size, method, backend, route in product(SIZES, METHODS, ("cpu", peer), ROUTES)}
    observed = {(key(row), row["seed"]) for row in attempts}
    need(len(attempts) == 288 and observed == set(product(expected, SEEDS))
         and len(cells) == 96 and {key(row) for row in cells} == expected,
         "The audited report must contain both complete six-size workstations and all three planned seeds")
    reasons = Counter(row["status"] for row in cells if row["pending_count"]
                      or row["status"] not in MEASURED | CENSORED)
    need(not reasons, f"Final handoff refused. Pending or ineligible cells {dict(reasons)}")
    for row in attempts:
        diagnosed_native = (row["status"] == "worker_failed"
                            and row.get("status_group") == "native_ram_limit"
                            and row.get("native_refusal_log_sha256")
                            and row.get("native_refusal_plan_sha256")
                            and row.get("native_refusal"))
        terminal = {"pass", "skipped_one_hour_rule", "timeout", "hardware_limited",
                    "ram_cap", "vram_cap", "unified_memory_cap"}
        need(not row["is_smoke"] and (row["status"] in terminal or diagnosed_native),
             "An unsupported or incomplete attempt cannot enter the final report")
        verify_terminal_limit(row)
    for site, method in product(PEERS, METHODS):
        need(any(row["site"] == site and row["method"] == method and row["status"] in MEASURED
                 for row in cells), f"{site} {method} has no publication-eligible fit")
    for row in cells:
        if row["status"] not in MEASURED:
            need("time_s" not in row and "host_gib" not in row,
                 "A capacity-limited cell must not carry a plotted fit")
            continue
        metrics = ["time_s", "host_gib"]
        if row["backend"] == "cuda":
            metrics.append("cuda_gib")
        if row["site"] == "mac":
            metrics.append("mac_footprint_gib")
        for metric in metrics:
            n = 3 if row["status"] == "measured" else 1
            need(row.get(metric + "_n") == n and all(positive(row.get(metric + suffix))
                     for suffix in ("", "_min", "_max")), f"Required {metric} was not fully audited for {key(row)}")
            need(row[metric + "_min"] <= row[metric] <= row[metric + "_max"],
                 f"Invalid measured range for {key(row)}")


def tables(repo, staged, cells):
    methods = {"fig:tsne-size": ("tsne", "t-SNE"), "fig:umap-size": ("umap", "Fuzzy UMAP")}
    evidence = f"replication/{replay.EVIDENCE}"
    command = "python3 -B replication/replay-workstation-figures.py"
    for filename, label_name in (("publication-index.csv", "label"), ("main-results-map.csv", "label")):
        src = repo / filename
        with src.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        visited = set()
        for row in rows:
            label = row[label_name]
            if label not in methods:
                continue
            method, title = methods[label]
            visited.add(label)
            counts = Counter(item["status"] for item in cells if item["method"] == method)
            scope = summary_scope(counts)
            if filename == "publication-index.csv":
                row.update(display_title=f"{title} time and memory on Linux and macOS",
                           evidence_status="verified_terminal_workstation_series",
                           evidence_sources=f"{evidence}/{{manifest.json,cells.csv,attempts.csv,coverage.md}}",
                           replay=command, scope_and_remaining_gaps=scope,
                           baseline_item="Source-locked workstation rerun")
            else:
                row.update(source_or_input=f"{evidence}/manifest.json; {evidence}/cells.csv",
                           render_or_runner=command, scope_and_eligibility=scope)
        need(visited == set(methods), f"{filename} does not link both figure labels")
        with (staged / filename).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, quoting=csv.QUOTE_ALL)
            writer.writeheader()
            writer.writerows(rows)
    mapping = (repo / "benchmark-map.md").read_text()
    for number, (method, title) in enumerate(methods.values(), 2):
        scope = summary_scope(Counter(row["status"] for row in cells if row["method"] == method))
        pattern = rf"(?m)^(\| \[Figure {number}\]\([^)]+\))[^\n]*$"
        replacement = (f" {title} time and memory on Linux and macOS | "
                       f"{evidence}/manifest.json | {command} | {scope} |")
        mapping, count = re.subn(pattern, lambda match: match[1] + replacement, mapping)
        need(count == 1, f"The benchmark map does not link Figure {number}")
    (staged / "benchmark-map.md").write_text(mapping)


def summary_scope(counts):
    return (f"48 planned cells. {counts['measured']} three-seed summaries, "
            f"{counts['single_long']} verified single-fit cells over one hour, "
            f"{counts['memory_limit']} memory-limited, {counts['ssd_limit']} SSD-limited, "
            f"{counts['native_ram_limit']} declined by native RAM admission, "
            f"{counts['resource_limit']} other capacity limits, and {counts['timeout']} timeouts. "
            "Embedding timings exclude KNN.")


def replace_once(text, old, new):
    need(text.count(old) == 1, "A known publication source anchor changed")
    return text.replace(old, new)


def stage_text(jss, staged, cells):
    replication = staged / "replication"
    source = (jss / "results.tex").read_text()
    start = source.index(r"\label{sec:sample-size-results}") + len(r"\label{sec:sample-size-results}")
    finish = source.index(r"\subsection{Comparisons with established software}", start)
    existing = source[start:finish]
    need(all(existing.count(r"\label{fig:" + label + "}") == 1
             for label in ("tsne-size", "umap-size")), "Unexpected figure section structure")
    counts = {method: Counter(row["status"] for row in cells if row["method"] == method)
              for method in METHODS}
    section = r"""

Figures~\ref{fig:tsne-size} and~\ref{fig:umap-size} compare resident and
file-backed fits on 1, 2, 5, 10, 20 and 50 million Deep1B rows on Linux
(Intel Core i7-13700 and GeForce RTX 5060 Ti) and the Apple M3 Ultra.
Each CPU fit used eight native workers. The accelerator fits used one
CUDA or Metal GPU. At each size, both methods and storage routes on the
same workstation used a shared rank-30 graph, with the measured recall
recorded separately from its 0.99 target. The input prefixes match across
workstations. File-backed limits were 16~GiB of host RAM and, for CUDA,
12~GiB of device memory on Linux, and 28~GiB of unified memory on macOS.

"""
    def outcomes(method):
        sentence = summary_scope(counts[method])
        return sentence.removeprefix("48 planned cells. ").removesuffix(
            " Embedding timings exclude KNN.")
    section += f"t-SNE yielded {outcomes('tsne')}\nFuzzy UMAP yielded {outcomes('umap')}\n"
    section += r"""
The replication coverage report identifies measured capacity limits,
native RAM admission refusals and verified time limits separately.
If shown, a dagger identifies a descriptive observation
whose audited input graph fell below the selected recall target. The figures
report timed process RSS and CUDA VRAM separately from the complete Apple
worker's physical footprint, which uses unified memory.

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/deep1b-tsne-scale.pdf}
\caption{t-SNE time and peak memory on six Deep1B prefixes on Linux and
macOS. The timed fit includes graph access, affinity preparation,
initialization, 750 iterations at perplexity 10, and layout output. It
excludes KNN search. Points show three-seed medians and whiskers show
ranges. Diamonds mark verified single fits exceeding one hour under
the replication policy. Capacity limits and timeouts have no timing point.}
\label{fig:tsne-size}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/deep1b-umap-scale.pdf}
\caption{Fuzzy UMAP time and peak memory on the same Deep1B inputs as
Figure~\ref{fig:tsne-size}. The timed fit includes graph access, fuzzy
graph preparation, initialization, 200 epochs, and layout output. It
excludes KNN search. Points, whiskers, diamonds and resource measurements
have the same definitions as in Figure~\ref{fig:tsne-size}.}
\label{fig:umap-size}
\end{figure}

\clearpage
"""
    (staged / "results.tex").write_text(source[:start] + section + source[finish:])
    tables(jss / "replication", replication, cells)
    original = jss / "replication"
    master = (original / "render-main-results.py").read_text()
    master = replace_once(master, "import argparse\n", "import argparse\nimport subprocess\nimport sys\n")
    old_renderer = master.index("def render_sizes(")
    next_renderer = master.index("def complete_gpu_fits(", old_renderer)
    master = master[:old_renderer] + master[next_renderer:]
    old_main = master.index("def main():")
    entry = master.index('if __name__ == "__main__":', old_main)
    main = """def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    subprocess.run([sys.executable, "-B", str(ROOT / "replay-workstation-figures.py")],
                   check=True)
    render_gpu(read_csv(ROOT / "figure4-resident-rtx.csv"), ROOT.parent / "figures")


"""
    master = master[:old_main] + main + master[entry:]
    (replication / "render-main-results.py").write_text(master)
    text = (original / "replay-map.md").read_text()
    start = text.index("This redraws Figures 2 and 3")
    finish = text.index("Verify the Figure 6 terminal receipts", start)
    old = ("This redraws the final two-workstation Figures 2 and 3 from their sealed evidence "
           "and replays Figure 6. To replay Figures 2 and 3 alone run "
           "python3 -B replication/replay-workstation-figures.py. "
           "The final coverage and all 288 seed outcomes are in workstation-figures-2-3-final. "
           "The older five-size ledgers remain archival and cannot replace the two-workstation panels.\n\n")
    (replication / "replay-map.md").write_text(text[:start] + old + text[finish:])
    text = (original / "main-results.md").read_text()
    heading = "## Workstation size comparison\n\n"
    start = text.index(heading)
    finish = text.index("## Resident GPU allocation comparison", start)
    new = ("The final two-workstation size figures use the sealed receipts in "
           "workstation-figures-2-3-final. Run python3 replication/replay-workstation-figures.py "
           "from the manuscript source directory to replay them. The five-size ledgers remain "
           "archival. They do not contribute data to the two-workstation plots.\n\n")
    (replication / "main-results.md").write_text(text[:start] + heading + new + text[finish:])


def handoff(companion, inputs, output, receipts_only, manuscript_source=None):
    need(not output.exists(), "Use a new output directory")
    need(not output.is_relative_to(companion), "Stage the handoff outside the manuscript checkout")
    jss = manuscript_source or companion / "manuscript/jss"
    need((jss / "results.tex").is_file() and (jss / "replication").is_dir(),
         "Supply --manuscript-source with the authoritative JSS source and replication directory")
    need(not output.is_relative_to(jss), "Stage the handoff outside the JSS source directory")
    report_dir = companion / replay.BENCHMARK
    tool = replay.renderer(report_dir)
    normalized = [(site, (inputs[site][0], inputs[site][1])) for site in PEERS]
    provenance = {}
    for site, (plan_path, root) in normalized:
        lock_path = root / "campaign-lock.json"
        need(lock_path.is_file(), f"{site} campaign lock is missing")
        lock = json.loads(lock_path.read_text())
        replay.verify_runner_source(report_dir, site, lock["source_code_sha256"])
        provenance[site] = {
            "plan_sha256": digest(plan_path), "campaign_lock_sha256": digest(lock_path),
            **{name: lock[name] for name in (
                "package_source", "native_library_sha256", "source_code_sha256", "system")},
            "prefix_payload_sha256": json.loads(plan_path.read_text())["reference"][
                "prefix_payload_sha256"],
        }
    attempts, cells = tool.collect(normalized, receipts_only)
    eligibility(attempts, cells)
    import matplotlib
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "handoff"
        staged = bundle / "manuscript/jss"
        figures = staged / "figures"
        evidence = staged / "replication" / replay.EVIDENCE
        figures.mkdir(parents=True)
        evidence.mkdir(parents=True)
        copy2(REPLAY, evidence.parent / REPLAY.name)
        tool.write_csv(evidence / "attempts.csv",
                       [{col: r.get(col) for col in ATTEMPT_COLUMNS} for r in attempts])
        tool.write_csv(evidence / "cells.csv", cells)
        written = list(tool.render(cells, figures, report_dir / "plot_style.py"))
        need(tuple(written) == replay.PLOTS, "The audited report did not render both panels")
        (evidence / "coverage.md").write_text(tool.human_table(cells, False, written), encoding="utf-8")
        meta = {"schema": "fer-jss-workstation-figures-final-v1",
                "audited_utc": datetime.now(timezone.utc).isoformat(), "campaigns": provenance,
                "evidence_sha256": {p.name: digest(p) for p in sorted(evidence.iterdir())},
                "report_sha256": {name: digest(report_dir / name) for name in (
                    "render_figure_2_3.py", "plot_style.py", "figure_receipts.py")},
                "plot_sha256": {p.name: digest(p) for p in sorted(figures.iterdir())},
                "render_matplotlib": matplotlib.__version__,
                "attempts": len(attempts), "cells": len(cells)}
        (evidence / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        stage_text(jss, staged, cells)
        old = {str(p.relative_to(bundle)): digest(jss / p.relative_to(staged))
               for p in staged.rglob("*") if p.is_file()
               and (jss / p.relative_to(staged)).is_file()}
        (bundle / "base-source-sha256.json").write_text(json.dumps(old, indent=2, sort_keys=True) + "\n")
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--companion", type=Path, required=True)
    parser.add_argument("--manuscript-source", type=Path,
                        help="Authoritative JSS TeX and replication directory if kept separately")
    parser.add_argument("--linux", type=Path, nargs=2, required=True, metavar=("PLAN", "RESULTS"))
    parser.add_argument("--mac", type=Path, nargs=2, required=True, metavar=("PLAN", "RESULTS"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipts-only", action="store_true")
    args = parser.parse_args()
    inputs = {"linux": args.linux, "mac": args.mac}
    try:
        manuscript = args.manuscript_source.resolve() if args.manuscript_source else None
        handoff(args.companion.resolve(), inputs, args.output.resolve(), args.receipts_only,
                manuscript)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"Handoff refused. {error}\n")
