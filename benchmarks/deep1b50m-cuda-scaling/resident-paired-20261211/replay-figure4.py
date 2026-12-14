"""Insert the verified resident Figure 4 into the confirmed 20-page JSS article."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import pymupdf as pdf

import report


BASE_SHA256 = "80429fd12b840660ef9ba29691b5ec9d1b67e1bfe72ff49e35296dfab6155cb7"
RESULTS, FIGURE, DISCUSSION = 8, 12, 16
BODY_SIZE = 10.91
PLOT = pdf.Rect(43, 144, 552, 495)
CAPTION = pdf.Rect(81, 518, 522, 668)
RESULTS_BOX = pdf.Rect(81, 136, 522, 344)
FOLLOWING_SECTIONS = pdf.Rect(77, 271, 530, 688)
RESULTS_SHIFT = pdf.Point(0, 78)
DISCUSSION_BOX = pdf.Rect(81, 589, 522, 670)
REDACTIONS = {
    RESULTS: pdf.Rect(76, 134, 531, 688),
    FIGURE: pdf.Rect(77, 143, 526, 516),
    DISCUSSION: pdf.Rect(78, 586, 526, 636),
}
OUTSIDE_SCOPE = {"unsupported"}
TERMINAL_UNMEASURED = {
    "audit_incomplete", "blocked_knn", "canceled", "cancelled", "cleanup_unverified",
    "failed", "job_error", "missing_terminal", "no_artifacts", "recall_miss", "timed_out",
    "timeout", "cuda_capacity",
}
BASELINES = {
    ("rtx-pro-6000", arm, 1, operation)
    for arm in ("native", "nvidia") for operation in ("knn", "pca", "umap")
} | {("rtx-pro-6000", "native", 1, "tsne")}
NVIDIA_TSNE = ("rtx-pro-6000", "nvidia", 1, "tsne")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(row):
    return row["hardware"], row["implementation"], row["allocation"], row["operation"]


def csv_values(rows):
    return [{key: "" if value is None else str(value) for key, value in row.items()}
            for row in rows]


def validate_measurement(row, missing_quality=False):
    hardware, arm, count, method = identity(row)
    actual = row["actual_gpus"]
    if actual != (1 if arm == "nvidia" and method == "umap" else count):
        raise ValueError(f"Fit-device receipt disagrees with the declared route {identity(row)}")
    if arm == "nvidia" and method in {"tsne", "umap"} and row["graph_build_gpus"] != count:
        raise ValueError(f"Missing graph-build device audit {identity(row)}")
    if hardware != "rtx-pro-6000":
        raise ValueError("Figure 4 requires RTX PRO 6000 GPUs")
    if not row["backend"] or "cuda" not in row["backend"].lower():
        raise ValueError(f"Missing observed CUDA backend for {identity(row)}")
    for metric in ("time_s", "peak_ram_gib", "peak_total_vram_gib", "peak_card_vram_gib"):
        v = row[metric]
        if not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"Missing positive {metric} for {identity(row)}")
    for metric in (("recall_at_30", "held_out_recall") if method == "knn"
                   else ("trustworthiness", "preserve_at_30")):
        v = row[metric]
        if method != "knn" and missing_quality and v is None:
            continue
        if not isinstance(v, (float, int)) or not 0 <= v <= 1:
            raise ValueError(f"Missing audited {metric} for {identity(row)}")
    if method == "knn" and arm == "native" and min(
            row["recall_at_30"], row["held_out_recall"]) <= .99:
        raise ValueError(f"Native KNN falls below the audited recall criterion for {identity(row)}")


def validate_recovered_cell(run, provider, row):
    """Recheck the full worker evidence even if the reporter has withheld this row."""
    hardware, arm, _, method = identity(row)
    if (hardware != "rtx-pro-6000" or arm != "nvidia"
            or provider.get("terminal_evidence") != "provider_exit_recovery"
            or provider.get("terminal_receipt") != "recovered-terminal.json"
            or provider.get("provider_stage") != "COMPLETED"
            or (run / "terminal.json").exists()):
        raise ValueError(f"Invalid recovered terminal binding for {identity(row)}")
    terminal = json.loads((run / "recovered-terminal.json").read_text())
    proof = terminal.get("cell_evidence", {}).get(method, {})
    case = run / "full" / f"nvidia-{method}"
    result = json.loads((case / "result.json").read_text())
    attempt = json.loads((case / "attempt.json").read_text())
    if (terminal.get("schema") != "figure4/provider-exit-recovery/1"
            or terminal.get("derived") is not True or terminal.get("status") != "pass"
            or terminal.get("cleanup_verified") is not True
            or terminal.get("cleanup_evidence") != "required_by_sealed_successful_exit"
            or terminal.get("job_id") != provider.get("job_id")
            or terminal.get("archive_sha256") != provider.get("archive_sha256")
            or terminal.get("provider_stage") != provider.get("provider_stage")
            or not terminal.get("provider_finished_at")
            or terminal.get("provider_finished_at") != provider.get("finished_at")
            or terminal.get("cases", {}).get("full", {}).get("nvidia", {}).get(method) != "pass"
            or proof.get("result_sha256") != file_hash(case / "result.json")
            or proof.get("attempt_sha256") != file_hash(case / "attempt.json")
            or result.get("status") != "pass" or result.get("rows") != 50_000_000
            or result.get("stage") != method or result.get("storage") != "resident"
            or attempt.get("status") != "pass" or attempt.get("cleanup_verified") is not True
            or row["status"] != "pass" or row.get("terminal_evidence") != "provider_exit_recovery"):
        raise ValueError(f"Invalid recovered worker proof for {identity(row)}")
    if method == "knn":
        graph = result.get("graph", {})
        if (proof.get("row_audit") != "observed_full_knn_graph"
                or proof.get("exact_reference_receipt") is not True
                or (graph.get("audited_rows"), graph.get("rows"), graph.get("k")) != (50_000_000, 50_000_000, 30)):
            raise ValueError(f"Invalid recovered full-row KNN proof for {identity(row)}")
        return False
    extent = (50_000_000, 400_000_000, result.get("layout_sha256"))
    quality = case / "quality.json"
    if ((result.get("finite_rows"), result.get("coordinate_bytes"), result.get("layout_sha256")) != extent
            or not re.fullmatch(r"[0-9a-f]{64}", extent[2] or "")
            or (proof.get("rows"), proof.get("coordinate_bytes"), proof.get("coordinate_sha256")) != extent
            or proof.get("row_audit") != "observed_worker_full_layout"
            or proof.get("independent_layout_check") != "required_by_sealed_successful_exit"
            or proof.get("durable_layout_verified") is not False
            or proof.get("quality_scores_retained") is not quality.is_file()):
        raise ValueError(f"Invalid recovered full-row layout proof for {identity(row)}")
    if quality.is_file():
        record = json.loads(quality.read_text())
        if (record.get("all_finite") is not True or record.get("dimensions") != 2
                or (record.get("rows"), record.get("bytes"), record.get("sha256")) != extent):
            raise ValueError(f"Retained quality report disagrees with recovered layout for {identity(row)}")
        return False
    if any(row[key] is not None for key in ("trustworthiness", "preserve_at_30")):
        raise ValueError(f"Numerical quality scores lack a retained receipt for {identity(row)}")
    return True


def read_results(receipts, table, synthetic):
    collection = json.loads((receipts / "collection.json").read_text())
    if collection.get("campaign") != "figure4-resident-paired-20261211":
        raise ValueError("Use the resident Deep1B 50M campaign receipt snapshot")
    is_fixture = collection.get("evidence_class") == "synthetic"
    if is_fixture != synthetic:
        raise ValueError("Synthetic fixtures require --synthetic-fixture, and only for test output")
    rows = list(report.rows(receipts))
    with table.open(newline="") as stream:
        if list(csv.DictReader(stream)) != csv_values(rows):
            raise ValueError("The report CSV differs from the selected immutable receipt snapshot")
    recovered = {}
    for row in rows:
        if row["status"] in OUTSIDE_SCOPE or identity(row) == NVIDIA_TSNE:
            continue
        case = f"{row['implementation']}-{row['hardware']}-g{row['allocation']}"
        run = receipts / case
        provider = report.read_json(run / "provider.json")
        if (provider.get("terminal_evidence") == "provider_exit_recovery"
                or provider.get("terminal_receipt") == "recovered-terminal.json"):
            recovered[identity(row)] = validate_recovered_cell(run, provider, row)
    measured = {identity(row): row for row in rows if row["status"] == "pass"}
    missing = BASELINES - measured.keys()
    capacity_failed = any(identity(row) == NVIDIA_TSNE and row["status"] == "cuda_capacity"
                          for row in rows)
    if NVIDIA_TSNE not in measured and not capacity_failed:
        missing.add(NVIDIA_TSNE)
    if missing:
        raise ValueError(f"Missing audited one-card RTX baseline cases: {sorted(missing)}")
    pending = [identity(row) for row in rows if row["status"] not in (
        {"pass"} | OUTSIDE_SCOPE | TERMINAL_UNMEASURED)]
    if pending:
        raise ValueError(f"The scaling campaign still has unresolved cells: {pending}")
    if not any(key[2] > 1 for key in measured):
        raise ValueError("At least one audited multi-GPU fit is required for the scaling figure")
    for row in measured.values():
        case = f"{row['implementation']}-{row['hardware']}-g{row['allocation']}"
        selected = collection.get("cases", {}).get(case, {})
        worker = row.get("terminal_evidence") == "worker_audited_partial_allocation"
        separate_tsne = identity(row) == NVIDIA_TSNE
        if worker:
            entry = selected.get("worker_scope_methods", {}).get(row["operation"], {})
        else:
            entry = selected.get("tsne_retry", {}) if separate_tsne else selected
        path = (receipts / "attempts" / row["job_id"]
                if worker or separate_tsne else receipts / case)
        provider = json.loads((path / "provider.json").read_text())
        declared = entry.get("job_id")
        if (provider.get("artifact_binding_verified") is not True
                or provider.get("provider_terminal") is not True
                or declared != row["job_id"] or provider.get("job_id") != row["job_id"]
                or not re.fullmatch(r"[0-9a-f]{24}", row["job_id"] or "")):
            raise ValueError(f"Missing verified provider and source binding for {identity(row)}")
        if worker and any(row.get(field) is not None
                          for field in ("trustworthiness", "preserve_at_30")):
            raise ValueError(f"Independent quality cannot be inferred from the worker audit: {identity(row)}")
        validate_measurement(row, missing_quality=worker or recovered.get(identity(row), False))
    planned = sum(row["status"] not in OUTSIDE_SCOPE for row in rows)
    return rows, len(measured), planned, capacity_failed


def require_matching_plot(rows, supplied, temporary):
    """Verify the supplied vector page matches the selected CSV and receipt snapshot."""
    target = temporary / "reproduced-figure4"
    report.render(rows, target)
    with pdf.open(supplied) as found, pdf.open(target.with_suffix(".pdf")) as expected:
        if (len(found) != 1 or found[0].rect != expected[0].rect or found[0].get_images()
                or not found[0].get_drawings() or
                found[0].get_pixmap(dpi=144, alpha=False).digest !=
                expected[0].get_pixmap(dpi=144, alpha=False).digest):
            raise ValueError("The supplied PDF is not the vector Figure 4 produced from the audited rows")


def scaling_results(rows, measured, planned, capacity_failed):
    observed = {(row["implementation"], row["operation"], row["allocation"]): row
                for row in rows if row["status"] == "pass"}
    def time(arm, method, count):
        return observed[arm, method, count]["time_s"]

    def seconds(arm, method, count, digits=0):
        return f"{time(arm, method, count):.{digits}f}"

    overview = (f"Figure 4 reports {measured} audited resident fits from {planned} planned runs "
        "on 1, 2, 4 and 8 RTX PRO 6000 GPUs. Layout clocks include graph preparation, "
        "loading of supplied starts and optimisation. KNN search and PCA are separate "
        "benchmarks. Starts are generated in advance and shared by both UMAP workflows.")
    if not all((arm, method, n) in observed for arm, methods in (
            ("native", ("knn", "pca", "tsne", "umap")),
            ("nvidia", ("knn", "pca", "umap"))) for method in methods for n in (1, 4, 8)):
        return overview + "\n" + (
            "Supplementary Tables S28 and S29 report earlier hardware and batching results. "
            "Supplementary Table S27 profiles the earlier eight-GPU UMAP fit.")

    best = min(report.SCALING, key=lambda n: time("native", "knn", n))
    knn = (
        f"faissR's cuVS-backed CAGRA NN-descent took {seconds('native', 'knn', 1)} s on one GPU "
        f"and {seconds('native', 'knn', best)} s on {best}. At eight it took "
        f"{seconds('native', 'knn', 8)} s. RAPIDS cuVS all-neighbours NN-descent fell "
        f"from {seconds('nvidia', 'knn', 1)} to {seconds('nvidia', 'knn', 8)} s. "
        "Held-out recall exceeded 0.99 for both. Rank-two PCA fell from "
        f"{seconds('native', 'pca', 1, 1)} to {seconds('native', 'pca', 8, 1)} s "
        f"with fastEmbedR and {seconds('nvidia', 'pca', 1, 1)} to "
        f"{seconds('nvidia', 'pca', 8, 1)} s with cuML. "
        "Distributed cuML PCA includes Dask setup, distribution and collection.")
    tsne_factor = time("native", "tsne", 1) / time("native", "tsne", 8)
    umap_factor = time("native", "umap", 1) / time("native", "umap", 8)
    tsne_limit = ("Single-GPU cuML FFT t-SNE reached the device-memory limit. "
                  if capacity_failed else "cuML FFT t-SNE used a single GPU. ")
    embeddings = (
        f"fastEmbedR gained {tsne_factor:.2f}-fold for t-SNE "
        f"({seconds('native', 'tsne', 1)} to {seconds('native', 'tsne', 8)} s) and "
        f"{umap_factor:.2f}-fold for fuzzy UMAP "
        f"({seconds('native', 'umap', 1)} to {seconds('native', 'umap', 8)} s). "
        f"{tsne_limit}cuML UMAP took {seconds('nvidia', 'umap', 1)} and "
        f"{seconds('nvidia', 'umap', 8)} s with one and eight allocated GPUs. "
        "Its layout used one GPU with a distributed cuVS KNN graph. "
        "Supplementary Tables S28 and S29 and Supplementary Table S27 give earlier results.")
    return "\n".join((overview, knn, embeddings))


def text_for_figure(measured, planned, capacity_failed, recovered, worker, rows):
    single_tsne = ("cuML t-SNE reached the device-memory limit on one card. " if capacity_failed
                   else "The t-SNE pair uses the same schedule and library-specific initialisation. ")
    results = scaling_results(rows, measured, planned, capacity_failed)
    caption = (
        "Figure 4: Resident Deep1B 50M workflows on 96 GB RTX PRO 6000 GPUs. "
        "Each row uses one logarithmic axis range. The KNN and rank-two PCA clocks "
        "time their respective workflows. Layout clocks start from supplied 30-neighbour graphs. "
        "They include loading supplied starts and exclude PCA, KNN search and generating those starts. "
        f"{single_tsne}"
        "Each point represents one fit. Device counts refer to allocations. The cuML UMAP layout "
        "uses one GPU after graph construction. Worker-lifetime memory is sampled. Total VRAM "
        "is the peak simultaneous sum and card VRAM is the largest individual peak."
    )
    if recovered:
        caption += (" Some timings were recovered from provider records and all-row audits."
                    " Unavailable quality scores are flagged in the replication table.")
    if worker:
        caption += (" One-card fastEmbedR PCA and t-SNE use audited worker records"
                    " from the first allocation.")
    umap = {row["allocation"]: row for row in rows
            if row["implementation"] == "native" and row["operation"] == "umap"
            and row["status"] == "pass"}
    discussion = (
        "The completed Deep1B fits demonstrate two configurations at one billion rows. "
        "The original UMAP tails motivate further checks of neighbour repair and optimisation. "
        "In Figure 4, graph preparation constrains the gain from distributing fastEmbedR UMAP. ")
    if 1 in umap and 8 in umap:
        discussion += (
            f"From one to eight GPUs, its VRAM peak per card falls from "
            f"{umap[1]['peak_card_vram_gib']:.1f} to {umap[8]['peak_card_vram_gib']:.1f} GiB "
            f"and the aggregate peak rises to {umap[8]['peak_total_vram_gib']:.1f} GiB.")
    return results, caption, discussion


def original_font(document):
    for entry in document[RESULTS].get_fonts():
        if entry[3] == "Latin Modern Roman 10 Regular":
            raw = document.extract_font(entry[0])[3]
            if raw:
                return raw
    raise ValueError("The confirmed manuscript body font is missing")


def insert_prose(page, box, text, font, lineheight=1.24):
    page.insert_font(fontname="LMResidentFigureFour", fontbuffer=font)
    spare = page.insert_textbox(box, text, fontsize=BODY_SIZE, lineheight=lineheight,
                                fontname="LMResidentFigureFour")
    if spare < 0:
        raise ValueError(f"Figure 4 text exceeds the allocated space on page {page.number + 1}")


def confirm_original(document):
    if len(document) != 20:
        raise ValueError("Use the confirmed 20-page article")
    anchors = ((RESULTS, "Audited timings cover 3 of the 24 planned cases"),
               (FIGURE, "Figure 4: Fit time and audit status"),
               (DISCUSSION, "gives a single-GPU baseline for the device-count comparison"))
    for page, phrase in anchors:
        if phrase not in " ".join(document[page].get_text(sort=True).split()):
            raise ValueError(f"The original Figure 4 passage cannot be located on page {page + 1}")


def insert_plot(document, source, panel, measured, planned, capacity_failed, synthetic,
                recovered=False, worker=False, rows=()):
    font = original_font(document)
    results, caption, discussion = text_for_figure(
        measured, planned, capacity_failed, recovered, worker, rows)
    for number, rect in REDACTIONS.items():
        page = document[number]
        page.add_redact_annot(rect, fill=False, cross_out=False)
        page.apply_redactions(images=pdf.PDF_REDACT_IMAGE_REMOVE,
                              graphics=pdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED)
    page = document[RESULTS]
    moved = FOLLOWING_SECTIONS + (0, RESULTS_SHIFT.y, 0, RESULTS_SHIFT.y)
    # Remove off-clip text before importing the vector excerpt. PDF text
    # extractors can otherwise expose the invisible source-page content.
    with pdf.open() as excerpt:
        excerpt.insert_pdf(source, from_page=RESULTS, to_page=RESULTS, links=False)
        crop = excerpt[0]
        for rect in (pdf.Rect(0, 0, crop.rect.width, FOLLOWING_SECTIONS.y0),
                     pdf.Rect(0, FOLLOWING_SECTIONS.y1, crop.rect.width, crop.rect.height)):
            crop.add_redact_annot(rect, fill=False, cross_out=False)
        crop.apply_redactions()
        page.show_pdf_page(moved, excerpt, 0, clip=FOLLOWING_SECTIONS)
    for link in source[RESULTS].get_links():
        if FOLLOWING_SECTIONS.contains(link["from"]):
            copied = {key: value for key, value in link.items() if key not in {"xref", "id"}}
            copied["from"] += (0, RESULTS_SHIFT.y, 0, RESULTS_SHIFT.y)
            page.insert_link(copied)
    insert_prose(page, RESULTS_BOX, results, font, lineheight=1.14)
    insert_prose(document[DISCUSSION], DISCUSSION_BOX, discussion, font, lineheight=1.17)
    figure = document[FIGURE]
    figure.show_pdf_page(PLOT, panel, 0, keep_proportion=True)
    insert_prose(figure, CAPTION, caption, font)
    if synthetic:
        for number, x, y in ((RESULTS, 249, 124), (FIGURE, 81, 127), (DISCUSSION, 81, 670)):
            document[number].insert_text((x, y), "SYNTHETIC TEST ONLY - NO BENCHMARK RESULTS",
                                          fontsize=10, color=(.67, 0, 0))
    for area in document[RESULTS].search_for("Figure 4", clip=RESULTS_BOX):
        document[RESULTS].insert_link({"kind": pdf.LINK_GOTO, "page": FIGURE, "from": area,
                                       "to": pdf.Point(PLOT.x0, PLOT.y0)})


def verify_article(base, revised, measured, planned, synthetic):
    preserve = {
        RESULTS: (pdf.Rect(0, 0, 595, 97), pdf.Rect(0, 769, 595, 841)),
        FIGURE: (pdf.Rect(0, 0, 595, 115), pdf.Rect(0, 669, 595, 841)),
        DISCUSSION: (pdf.Rect(0, 0, 595, 585), pdf.Rect(0, 676, 595, 841)),
    }
    with pdf.open(base) as old, pdf.open(revised) as new:
        if len(old) != len(new) or new.get_toc() != old.get_toc():
            raise ValueError("Article pagination or bookmarks changed")
        for i in range(len(old)):
            if old[i].rect != new[i].rect:
                raise ValueError(f"Page geometry changed on page {i + 1}")
            if i not in preserve and old[i].get_text(sort=True) != new[i].get_text(sort=True):
                raise ValueError(f"Untouched page {i + 1} changed its text")
            for clip in preserve.get(i, (old[i].rect,)):
                before = old[i].get_pixmap(clip=clip, dpi=96, alpha=False)
                after = new[i].get_pixmap(clip=clip, dpi=96, alpha=False)
                if before.digest != after.digest:
                    raise ValueError(f"Untouched rendering changed on page {i + 1}")
        moved = FOLLOWING_SECTIONS + (0, RESULTS_SHIFT.y, 0, RESULTS_SHIFT.y)
        before = old[RESULTS].get_text(clip=FOLLOWING_SECTIONS, sort=True)
        after = new[RESULTS].get_text(clip=moved, sort=True)
        if " ".join(before.split()) != " ".join(after.split()):
            raise ValueError("Relocated Sections 6.5 to 6.7 changed")
        original = "\n".join(page.get_text(sort=True) for page in old)
        updated = "\n".join(page.get_text(sort=True) for page in new)
        supplement = r"\b(Figure|Table)\s+(S\d+)\b"
        if re.findall(supplement, original) != re.findall(supplement, updated):
            raise ValueError("Supplementary references changed order or numbering")
        captions = r"\bFigure\s+([1-9]\d*):"
        if re.findall(captions, original) != re.findall(captions, updated):
            raise ValueError("Article figure numbering changed")
        if (f"{measured} audited resident fits from {planned}" not in " ".join(updated.split())
                or "3 of the 24 planned cases" in updated or "gives a single-GPU baseline" in updated
                or new[FIGURE].get_images() or not new[FIGURE].get_xobjects()
                or not any(link.get("page") == FIGURE for link in new[RESULTS].get_links())
                or ("SYNTHETIC TEST ONLY" in updated) != synthetic):
            raise ValueError("Figure 4 audit anchors differ from the selected resident report")


def replay(base, receipts, table, figure, output, synthetic=False):
    if output.exists() or output.is_symlink() or output.resolve() == base.resolve():
        raise FileExistsError("Use a new article output path")
    if synthetic and not output.resolve().is_relative_to(Path("/tmp")):
        raise ValueError("Synthetic fixture output must remain in /tmp")
    if file_hash(base) != BASE_SHA256:
        raise ValueError("Article digest differs from the confirmed 20-page manuscript")
    rows, measured, planned, capacity_failed = read_results(receipts, table, synthetic)
    recovered = any(row.get("terminal_evidence") in {"provider_exit_recovery", "provider_log_replay"}
                    for row in rows)
    worker = any(row.get("terminal_evidence") == "worker_audited_partial_allocation" for row in rows)
    with tempfile.TemporaryDirectory(prefix=".figure4-replay-", dir=output.parent) as staging:
        temporary = Path(staging)
        require_matching_plot(rows, figure, temporary)
        pending = temporary / "article.pdf"
        with pdf.open(base) as document, pdf.open(base) as source, pdf.open(figure) as panel:
            confirm_original(document)
            insert_plot(document, source, panel, measured, planned, capacity_failed, synthetic,
                        recovered, worker, rows)
            document.save(pending, garbage=4, deflate=True, no_new_id=True)
        verify_article(base, pending, measured, planned, synthetic)
        os.link(pending, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("article", "receipts", "table", "figure", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--synthetic-fixture", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    replay(args.article, args.receipts, args.table, args.figure, args.output, args.synthetic_fixture)
    print(f"{file_hash(args.output)}  {args.output.name}")


if __name__ == "__main__":
    main()
