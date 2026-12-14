"""Stage Table S2 and its three figures from a finished Ada comparison."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import importlib.util
import json
from math import isfinite
from pathlib import Path
import re
from shutil import copy2
import sys
import tempfile

from comparator_order import order_inputs


HERE = Path(__file__).resolve().parent
JSS = HERE.parent
COMPANION = JSS.parents[1]
ORIGINAL = Path("benchmarks/linux/ada-table-s2-rerun-20261211/runner/plan.tsv")
ARCHIVE = ORIGINAL.parent.parent / "bundled-faiss/evidence/terminal"
EVIDENCE = "ada-table-s2-final"
REPORT_FILES = ("attempts.csv", "completion-audit.csv", "method-cells.csv",
                "completion-summary.json")
FAMILIES = {"pca": ("PCA", "Supplementary Figure S2", "fig:pca"),
            "tsne": ("t-SNE", "Figure 4", "fig:cpu-tsne"),
            "umap": ("UMAP", "Figure 5", "fig:cpu-umap")}
PASS = "pass"
SKIP = "not_run_replication_policy"
CAPS = {"fit_time_limit": "Time limit", "memory_limit": "RAM limit"}
RETINA = {"fastembedr_tsne", "fastembedr_umap", "fastembedr_umap_binary"}
HISTORICAL = "f642d6c0058168ed99407828ad4cd9634967f27a"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path, delimiter=","):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def unique(records, fields):
    indexed = {tuple(row[k] for k in fields): row for row in records}
    need(len(indexed) == len(records), "Duplicate assignments in the Ada controls or report")
    return indexed


def verify_seal(directory, name, required):
    entries = (line.split(maxsplit=1) for line in (directory / name).read_text().splitlines())
    by_file = {}
    for checksum, path in entries:
        need(path not in by_file, f"Duplicate checksum in {name}")
        by_file[path] = checksum
    for path in required:
        need(path in by_file and digest(directory / path) == by_file[path],
             f"Missing or changed sealed record {path}")


def job_row(path, phase):
    values = [r["job_id"] for r in rows(path, "\t") if r["phase"] == phase]
    need(len(values) == 1 and re.fullmatch(r"\d+", values[0]), f"Missing Ada {phase} job")
    return values[0]


def verify_campaign(campaign, current_lock):
    bench = campaign / "benchmark"
    lock = bench / "source-lock.tsv"
    plan = bench / "plan.tsv"
    verify_seal(bench, "checksums.sha256", ("plan.tsv", "source-lock.tsv", "runtime-binding.tsv"))
    pins = dict(line.split("\t") for line in lock.read_text().splitlines())
    need(len(pins) == 3 and set(pins) == {"gpuinfo", "faissR", "fastEmbedR"}
         and all(re.fullmatch(r"[0-9a-f]{40}", commit) for commit in pins.values())
         and pins["fastEmbedR"] != HISTORICAL and lock.read_bytes() == current_lock.read_bytes(),
         "Ada source lock differs from the selected new runtime")
    runtime_hash = (bench / "runtime-binding.tsv").read_text().split("\t", 1)[0]
    need(re.fullmatch(r"[0-9a-f]{64}", runtime_hash), "Missing verified Ada runtime binding")
    report_job = job_row(campaign / "report-submission.tsv", "report")
    report = campaign / "reports" / f"slurm-{report_job}"
    need((report / "terminal.tsv").read_text().strip() == f"{report_job}\t0",
         "Ada report did not finish successfully")
    verify_seal(report, "results.sha256", REPORT_FILES)
    gate_job = job_row(campaign / "submission.tsv", "qualification_review")
    gate = campaign / "qualification/terminal.tsv"
    need(gate.read_text().strip() == f"{gate_job}\tverified\t0",
         "Ada qualification has no successful terminal receipt")
    return report, plan, lock, {"report_job": report_job, "qualification_job": gate_job,
                               "runtime_overlay_sha256": runtime_hash, "package_commits": pins,
                               "result_seal_sha256": digest(report / "results.sha256"),
                               "plan_sha256": digest(plan)}


def verify_assignments(report, plan, scope=ORIGINAL):
    key = ("dataset", "runner", "method", "seed")
    expected = unique(rows(COMPANION / scope, "\t"), key)
    actual = unique(rows(plan, "\t"), key)
    need(actual == expected, "Ada plan differs from the published four-core Table S2 protocol")
    attempts = unique(rows(report / "attempts.csv"), key)
    audited = unique(rows(report / "completion-audit.csv"), key)
    need(attempts.keys() == audited.keys() == expected.keys(),
         "Ada report does not account for every Table S2 assignment")
    metadata = json.loads((report / "completion-summary.json").read_text())
    counts = Counter(row["completion_disposition"] for row in audited.values())
    need(metadata["qualification_passed"] is True and metadata["dispositions"] == counts
         and metadata["planned_assignments"] == len(actual)
         and metadata["method_cells"] == len({k[:-1] for k in actual}),
         "Ada completion summary disagrees with the seed ledger")
    blockers = {state: count for state, count in counts.items()
                if state not in {PASS, SKIP, *CAPS}}
    need(not blockers, f"Table S2 still has unresolved assignments {blockers}")
    retina_recall = []
    for identity, row in audited.items():
        attempt = attempts[identity]
        status = row["completion_disposition"]
        need(attempt["status"] == status and row["workers"] == attempt["workers"] == "4"
             and row["timeout_s"] == attempt["timeout_s"] == "7200",
             f"Ada attempt differs from its completion audit for {identity}")
        if status != PASS:
            continue
        need(attempt["seconds"] == row["seconds"] and attempt["slurm_job"] == row["slurm_job"]
             and attempt["cpu_model"] == "Intel(R) Xeon(R) Gold 6442Y"
             and re.fullmatch(r"[0-9a-f]{64}", attempt["layout_sha256"]),
             f"Ada pass lacks matching fit and layout evidence for {identity}")
        if identity[0] == "Macosko2015_retina" and identity[2] in RETINA:
            recall = float(attempt["recall_at_30"])
            minimum = float(attempt["minimum_recall_half"])
            need(0.99 <= minimum <= recall <= 1 and attempt["exact_query_count"] == "512"
                 and attempt["recall_audit_scope"] == "same_timed_public_call",
                 f"Macosko retina same-fit recall audit did not pass for {identity}")
            retina_recall.append(recall)
    return counts, retina_recall, attempts


def load_tools():
    sys.path.insert(0, str(JSS / "analysis"))
    import render_table_s2_figures as figure
    spec = importlib.util.spec_from_file_location("supplement_tables", HERE / "build-supplement-tables.py")
    tables = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tables)
    return figure, tables


def visible(cell, group, times):
    if cell["status"] == PASS:
        return f"{float(cell['median_seconds']):,.3f}"
    if cell["status"] == "single_repetition":
        return f"{times[0]:,.3f}†"
    limits = {CAPS[row["disposition"]] for row in group if row["disposition"] in CAPS}
    need(limits and cell["status"] == "incomplete",
         "A Table S2 cell has no supported terminal fit or resource classification")
    return " / ".join(sorted(limits))


def draw_comparators(figure, evidence, jss):
    datasets, results = figure.load_rerun(evidence, interim=False)
    datasets = order_inputs(datasets)
    figure.matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    for family in FAMILIES:
        figure.draw(jss / "figures" / f"comparative-cpu-{family}", family, datasets, results,
                    "", publication=True)
    return datasets, results


def render(evidence, jss):
    figure, tables = load_tools()
    datasets, results = draw_comparators(figure, evidence, jss)
    output, counts = {}, {}
    for family, (label, _, _) in FAMILIES.items():
        methods = [m for _, members in figure.PANELS[family] for m in members]
        body = [{"dataset": {"TabulaMuris": "Tabula Muris"}.get(dataset,
                              figure.DISPLAY.get(dataset, dataset)),
                 "cells": {m: visible(*results[dataset, m]) for m in methods}}
                for dataset in datasets]
        output[label] = {"methods": methods, "rows": body}
        counts[family] = Counter(results[d, m][0]["status"] for d in datasets for m in methods)
    replication = jss / "replication"
    tables.EVIDENCE = replication / "supplement-evidence"
    (tables.EVIDENCE / "s2-display.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    copy2(evidence / "completion-summary.json", tables.EVIDENCE / "s2-summary.json")
    (replication / "supplement-s2.tex").write_text(tables.cpu_comparison() + "\n", encoding="ascii")
    return counts, results


def sentence(counts, retina):
    text = f"Of 462 assignments, {counts[PASS]} yielded eligible times."
    if counts["fit_time_limit"] or counts["memory_limit"]:
        text += (f" The two-hour fit limit accounted for {counts['fit_time_limit']} assignments"
                 f" and the memory limit for {counts['memory_limit']}.")
    if counts[SKIP]:
        text += f" The one-hour replication rule omitted {counts[SKIP]} repeat fits."
    if retina:
        text += (f" Audited Macosko retina fits had held-out recall at 30 from "
                 f"{min(retina):.4f} to {max(retina):.4f}.")
    return text


def imagenet(results, attempts):
    pairs = [("fastembedr_tsne", "fitsne"), ("fastembedr_umap", "uwot")]
    text = []
    for label, names, methods in zip(("t-SNE", "fuzzy UMAP"),
                                    (("fastEmbedR", "FIt-SNE"), ("fastEmbedR", r"\pkg{uwot}")), pairs):
        cells = [results["imagenet", method][0] for method in methods]
        if any(c["status"] != PASS for c in cells):
            continue
        times = [float(c["median_seconds"]) for c in cells]
        text.append(f"Median {label} time on ImageNet was {times[0]:,.3f} s for {names[0]}"
                    f" and {times[1]:,.3f} s for {names[1]}.")
        receipts = [a for a in attempts.values() if a["dataset"] == "imagenet" and a["method"] in methods]
        panels = {(a["quality_rows"], a["quality_input_identity"]) for a in receipts}
        metrics = [c[k] for k in ("median_trustworthiness", "median_preserve_at_30") for c in cells]
        if (len(panels) == 1 and next(iter(panels))[1] and all(metrics)
                and all(isfinite(float(value)) and 0 <= float(value) <= 1 for value in metrics)):
            tw1, tw2, p1, p2 = map(float, metrics)
            n = int(receipts[0]["quality_rows"])
            text.append(f"On the same {n:,}-row panel, trustworthiness at 30 was {tw1:.3f} and {tw2:.3f}."
                        f" Preservation at 30 was {p1:.3f} and {p2:.3f}.")
    return "\n".join(text)


def splice(text, before, after, replacement):
    need(text.count(before) == 1, "The expected Ada manuscript text anchor changed")
    first = text.index(before)
    last = text.index(after, first)
    return text[:first] + replacement + text[last:]


def manuscript(staged, source, counts, statuses, retina, results, attempts):
    text = (source / "results.tex").read_text()
    overview = sentence(statuses, retina)
    text = splice(text, "Of 462 assignments", r"Supplementary" + "\n",
                  overview + " The plots distinguish public R calls and direct Python fits. ")
    details = imagenet(results, attempts)
    text = splice(text, "On ImageNet, median t-SNE", "In a separate\nsupport-width",
                  details + "\n" if details else "")
    for family in ("tsne", "umap"):
        label = "t-SNE" if family == "tsne" else "fuzzy UMAP"
        total = sum(counts[family].values())
        shown = counts[family][PASS] + counts[family]["single_repetition"]
        caption = (f"\\caption{{Resident {label} elapsed time on eleven inputs using four\n"
                   "bound Xeon Gold 6442Y cores. Inputs are ordered by increasing\n"
                   f"row count. Of {total} cells, {shown} yielded eligible\n"
                   "timings. Points show three-seed medians, whiskers show ranges,\n"
                   "and diamonds mark single long fits. The legend and status labels\n"
                   "identify timing scopes and terminal fit outcomes.}\n")
        text = splice(text, r"\caption{Resident " + FAMILIES[family][0] + " elapsed time",
                      r"\label{" + FAMILIES[family][2] + "}", caption)
    (staged / "results.tex").write_text(text)

    text = (source / "supplement-body.tex").read_text()
    text = splice(text, "and a 62.50 GiB memory limit.", r"\begin{table}[p]",
                  "and a 62.50 GiB memory limit. " + overview + "\n\n")
    text = splice(text, "fit retained under the one-hour rule. Each time-limit entry",
                  "Rtsne includes PCA initialization.",
                  "fit retained under the one-hour rule. Limit labels identify cells\n"
                  "without an eligible timing because of the fit time or memory cap.\n")
    text = ordered_tables(text)
    complete = sum(c[PASS] for c in counts.values())
    single = sum(c["single_repetition"] for c in counts.values())
    text = splice(text, "The CPU comparison contains", "We timed public R calls",
                  f"The CPU comparison contains {complete} three-fit medians and {single} individual fits. ")
    pca = counts["pca"]
    text = splice(text, "prepared inputs, ordered by ", "Public R calls and direct Python",
                  f"prepared inputs, ordered by increasing row count. Of {sum(pca.values())} cells,\n"
                  f"{pca[PASS]} have three passing seeds. Points give medians and whiskers give\n"
                  "ranges. Diamonds mark single long fits. ")
    (staged / "supplement-body.tex").write_text(text)


def publication_index(staged, counts, statuses, retina):
    path = HERE / "publication-index.csv"
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        headers, records = reader.fieldnames, list(reader)
    scope = {label: f"{c[PASS] + c['single_repetition']} of {sum(c.values())} eligible cells."
             for family, (_, _, label) in FAMILIES.items() for c in (counts[family],)}
    scope["tab:cpu-comp"] = sentence(statuses, retina)
    selected = [row for row in records if row["label"] in scope]
    need(len(selected) == len(scope), "Ada publication display labels changed")
    for row in selected:
        row.update(baseline_item="Source-locked Ada rerun", evidence_status="verified_terminal",
                   evidence_sources=f"replication/{EVIDENCE}/{{manifest.json,completion-audit.csv,method-cells.csv}}",
                   replay="Replay CPU-PLOTS as documented in replay-map.md",
                   scope_and_remaining_gaps=scope[row["label"]])
        if row["label"] == "tab:cpu-comp":
            row["display_title"] = "Resident CPU comparator times"
    with (staged / "publication-index.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(records)
    replay_guide(staged, "python3 -B replication/prepare-ada-table-s2.py --replay",
                 f"The sealed Ada receipts in replication/{EVIDENCE} supply the data "
                 "for Figures 4 and 5, Supplementary Figure S2 and Supplementary Table S2. "
                 "The command replays the figures and table from the terminal fit audit.")


def replay_guide(staged, command, body):
    guide = (HERE / "replay-map.md").read_text()
    fence = chr(96) * 3
    (staged / "replay-map.md").write_text(splice(
        guide, "### CPU-PLOTS", "### Supplementary quantitative tables",
        f"### CPU-PLOTS\n\n{fence}sh\n{command}\n{fence}\n\n{body}\n\n"))


def ordered_tables(text):
    cpu = "Elapsed times in seconds for the resident CPU comparison."
    cuda = "Resident CUDA workflow times in seconds."
    return (text.replace(cpu + "\nValues are", cpu + "\nInputs are ordered by increasing row count.\nValues are", 1)
                .replace(cuda + " Values are", cuda + " Inputs are ordered by\n"
                         "increasing row count. Values are", 1))


def archived_order(output):
    """Stage a row-order edit from the existing historical measurements."""
    evidence = COMPANION / ARCHIVE
    verify_seal(evidence, "SHA256SUMS",
                ("completion-audit.csv", "method-cells.csv", "table-s2-display.json"))
    figure, tables = load_tools()
    staged = output / "manuscript/jss"
    replication = staged / "replication"
    (staged / "figures").mkdir(parents=True)
    replication.mkdir()
    draw_comparators(figure, evidence, staged)
    for number, text in (("s2", tables.cpu_comparison()), ("s3", tables.cuda_comparison())):
        (replication / f"supplement-{number}.tex").write_text(text + "\n", encoding="ascii")
    if all((JSS / name).is_file() for name in ("results.tex", "supplement-body.tex")):
        article = (JSS / "results.tex").read_text()
        for family in ("tsne", "umap"):
            start = article.index(r"\caption{Resident " + FAMILIES[family][0] + " elapsed time")
            end = article.index(r"\label{" + FAMILIES[family][2] + "}", start)
            caption = article[start:end]
            if "Inputs are ordered by increasing row count." not in caption:
                caption = splice(caption, "Inputs are ordered by median fastEmbedR",
                                 "Of ", "Inputs are ordered by increasing row count. ")
            article = article[:start] + caption + article[end:]
        (staged / "results.tex").write_text(article)
        supplement = (JSS / "supplement-body.tex").read_text()
        supplement = supplement.replace("prepared inputs, ordered by the fastEmbedR median.",
                                        "prepared inputs, ordered by increasing row count.")
        (staged / "supplement-body.tex").write_text(ordered_tables(supplement))
    replay_guide(replication,
                 "python3 -B replication/prepare-ada-table-s2.py --archived-order --output \"$REPLAY_OUT/cpu\"",
                 "Figures 4 and 5, Supplementary Figure S2, and Supplementary Tables S2 and S3 "
                 "use the prepared input manifest to order datasets by row count, breaking ties "
                 "alphabetically. This command replays the retained measurements.")


def manuscript_source(directory):
    source = directory if directory is not None else JSS
    files = [(source / name).is_file() for name in ("results.tex", "supplement-body.tex")]
    if directory is None and not any(files):
        return None
    need(all(files), "The manuscript source directory needs results.tex and supplement-body.tex")
    return source


def prepare(campaign, current_lock, output, source_override=None):
    need(not output.exists() and not output.is_relative_to(COMPANION),
         "Use a new output directory outside the companion checkout")
    report, plan, lock, provenance = verify_campaign(campaign, current_lock)
    statuses, retina, attempts = verify_assignments(report, plan)
    source = manuscript_source(source_override)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp) / "overlay"
        staged = bundle / "manuscript/jss"
        replication = staged / "replication"
        evidence = replication / EVIDENCE
        evidence.mkdir(parents=True)
        (replication / "supplement-evidence").mkdir()
        (staged / "figures").mkdir()
        for name in REPORT_FILES:
            copy2(report / name, evidence / name)
        copy2(lock, evidence / lock.name)
        provenance["files"] = {p.name: digest(p) for p in sorted(evidence.iterdir())}
        (evidence / "manifest.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
        counts, results = render(evidence, staged)
        if source is not None:
            manuscript(staged, source, counts, statuses, retina, results, attempts)
        publication_index(replication, counts, statuses, retina)
        bundle.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--verified-source-lock", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manuscript-source-dir", type=Path,
                        help="Also update the author copy of results.tex and supplement-body.tex")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--archived-order", action="store_true")
    args = parser.parse_args()
    try:
        need(args.manuscript_source_dir is None or not (args.replay or args.archived_order),
             "Use --manuscript-source-dir with a completed Ada campaign")
        if args.replay:
            evidence = HERE / EVIDENCE
            hashes = json.loads((evidence / "manifest.json").read_text())["files"]
            need(set(hashes) == {*REPORT_FILES, "source-lock.tsv"}, "Incomplete Ada publication evidence")
            need(all(checksum == digest(evidence / name) for name, checksum in hashes.items()),
                 "Ada publication evidence changed")
            render(evidence, JSS)
            return
        if args.archived_order:
            need(args.output and not args.output.exists()
                 and not args.output.resolve().is_relative_to(COMPANION),
                 "Use a new archive-display directory outside the companion checkout")
            with tempfile.TemporaryDirectory(dir=args.output.resolve().parent) as tmp:
                bundle = Path(tmp) / "overlay"
                archived_order(bundle)
                bundle.rename(args.output.resolve())
            return
        need(args.campaign and args.verified_source_lock and args.output,
             "Require the completed Ada campaign, verified source lock and a new output directory")
        prepare(args.campaign.resolve(), args.verified_source_lock.resolve(),
                args.output.resolve(), args.manuscript_source_dir)
    except (KeyError, OSError, StopIteration, TypeError, ValueError) as error:
        parser.exit(2, f"Ada handoff refused. {error}\n")


if __name__ == "__main__":
    main()
