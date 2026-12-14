"""Build Figure 2/3 plots and per-seed coverage from audited workstation receipts."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from itertools import product
import json
import math
from pathlib import Path
import runpy

from figure_receipts import (METHODS, ROUTES, ROWS, SIZES, SYSTEMS, aggregate,
                             collect_campaign, need, read, uncollected, write_csv)


LABEL = {"measured": "3/3 audited", "single_long": "1 audited, >1 h",
         "memory_limit": "Memory limit", "ssd_limit": "SSD limit", "resource_limit": "Resource limit",
         "native_ram_limit": "Native RAM admission",
         "blocked": "Blocked", "timeout": "Timeout", "failed": "Failed",
         "invalid_evidence": "Audit invalid", "pending": "Pending"}


def collect(inputs, receipts_only):
    requested = dict(inputs)
    need(len(requested) == len(inputs) and requested.keys() <= SYSTEMS.keys(),
         "Use at most one result directory per workstation")
    controls = {site: read(plan) for site, (plan, _) in requested.items()}
    if len(controls) == 2:
        linux, mac = (controls[site] for site in SYSTEMS)
        need(linux["package_main"] == mac["package_main"], "Linux and Mac package source locks disagree")
        for lds, mds in zip(linux["datasets"], mac["datasets"]):
            keys = ("rows", "input_payload_sha256", "fit_controls", "quality_rows", "exact_knn_rows")
            need(all(lds[k] == mds[k] for k in keys), "Linux and Mac input or comparison plan differs")
    attempts = []
    for site in SYSTEMS:
        if site in requested:
            attempts.extend(collect_campaign(site, *requested[site], receipts_only=receipts_only))
        else:
            attempts.extend(uncollected(site))
    return attempts, list(aggregate(attempts))


def human_table(cells, partial, figures):
    result = ["# Deep1B workstation embedding coverage", "",
              f"Receipt snapshot in UTC on {datetime.now(timezone.utc).isoformat(timespec='seconds')}.", "",
              "Time covers graph loading and preparation, initialization, optimization, and coordinate output. "
              "KNN construction and the separate output audit are excluded. The three-seed summaries use "
              "the median and minimum to maximum range. A diamond marks the first audited fit when it took "
              "more than one hour and the two planned later seeds were explicitly skipped.", "",
              "Process RSS is sampled inside the timed fit. CUDA VRAM is sampled for the owned CUDA process "
              "inside the timed fit. The Mac physical footprint is from the complete worker process and "
              "reports use of unified memory. These scopes are reported separately. Scratch use in the "
              "CSV covers allocated blocks in the fit output directory and excludes the shared input graph.", "",
              "Native RAM admission identifies an explicit refusal to allocate the resident graph "
              "under the available-memory policy. These cases have no fit time or measured RAM limit.", "",
              "Quality values in the CSV use exact neighborhoods within the fixed audit sample. "
              "† marks a valid input graph whose measured recall fell below the selected target.", ""]
    if partial:
        result += ["Some planned measurements are pending or have invalid evidence. "
                   "Treat this snapshot as preliminary.", ""]
    if not figures:
        result += ["This snapshot contains coverage and CSV records.", ""]
    for method in METHODS:
        result += [f"## {'t-SNE' if method == 'tsne' else 'UMAP'}", "",
                   "| System | Backend | Storage | " + " | ".join(f"{size}M" for size in SIZES) + " |",
                   "|" + "---|" * (3 + len(SIZES))]
        found = {(r["site"], r["backend"], r["storage"], r["rows"]): r
                 for r in cells if r["method"] == method}
        for site, (system, peer) in SYSTEMS.items():
            for backend, storage in product(("cpu", peer), ROUTES):
                statuses = []
                for rows in ROWS:
                    cell = found[site, backend, storage, rows]
                    status = LABEL[cell["status"]]
                    if cell.get("graph_recall_target_met") is False:
                        status += " †"
                    if cell["time_s_n"] and "time_s" not in cell:
                        status += f" ({cell['pass_count']}/3 audited)"
                    if cell["pending_count"] and cell["status"] != "pending":
                        status += f", {cell['pending_count']} pending"
                    statuses.append(status)
                backend_name = "CPU (8 workers)" if backend == "cpu" else "CUDA" if backend == "cuda" else "Metal"
                result.append("| " + " | ".join([system, backend_name, storage.replace("_", "-").capitalize(),
                                                  *statuses]) + " |")
        result.append("")
    return "\n".join(result)


def plot_axis(ax, scope, metric, baseline, show_empty=True):
    baseline["axis_style"](ax, SIZES)
    ax.set_xlim(0.84, 59)
    has_measurement = False
    for backend, (color, _) in baseline["BACKEND"].items():
        for route, (marker, style, _) in baseline["STORAGE"].items():
            found = {r["rows"] // 1_000_000: r for r in scope
                     if r["backend"] == backend and r["storage"] == route and metric in r}
            if not found:
                continue
            has_measurement = True
            valid = [found[n][metric] if n in found and found[n]["status"] == "measured"
                     else math.nan for n in SIZES]
            ax.plot(SIZES, valid, color=color, ls=style, lw=1)
            for size, point in found.items():
                value = point[metric]
                ax.errorbar(size, value,
                            yerr=[[max(0, value - point[f"{metric}_min"])],
                                  [max(0, point[f"{metric}_max"] - value)]],
                            color=color, fmt="D" if point["status"] == "single_long" else marker,
                            ms=4.3, elinewidth=0.8, capsize=1.8, zorder=3)
                if metric == "time_s" and point.get("graph_recall_target_met") is False:
                    ax.annotate("†", (size, value), xytext=(4, 3), textcoords="offset points",
                                color=color, fontsize=7)
    if show_empty and not has_measurement:
        ax.text(0.5, 0.48, "No audited measurements", transform=ax.transAxes,
                color="#525861", ha="center", va="center", fontsize=8)
    return has_measurement


def render(cells, output, accepted_renderer):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    baseline = runpy.run_path(str(accepted_renderer))
    for method in METHODS:
        cases = [r for r in cells if r["method"] == method]
        if not any("time_s" in cell for cell in cases):
            continue
        fig = plt.figure(figsize=(6.4, 4.9))
        grid = fig.add_gridspec(3, 2, left=.11, right=.97, top=.91, bottom=.23,
                              hspace=.46, wspace=.28)
        paired = {}
        for col, (site, (system, _)) in enumerate(SYSTEMS.items()):
            scope = [r for r in cases if r["site"] == site]
            for index, (metric, label) in enumerate((("time_s", "Time (s)"),
                                                     ("host_gib", "Process RSS (GiB)"))):
                ax = fig.add_subplot(grid[index, col], sharey=paired.get(metric))
                paired.setdefault(metric, ax)
                if col == 0:
                    ax.set_ylabel(label)
                if index == 0:
                    ax.set_title("Core i7-13700 / RTX 5060 Ti" if col == 0 else system)
                plot_axis(ax, scope, metric, baseline)
            ax = fig.add_subplot(grid[2, col])
            metric, label = (("cuda_gib", "CUDA VRAM (GiB)") if site == "linux"
                             else ("mac_footprint_gib", "Worker footprint (GiB)"))
            ax.set_ylabel(label)
            plot_axis(ax, scope, metric, baseline)
        handles = [Line2D([], [], color=color, label=label, lw=2)
                   for color, label in baseline["BACKEND"].values()]
        handles += [Line2D([], [], color="#40454b", marker=marker, linestyle=style, label=label)
                    for marker, style, label in baseline["STORAGE"].values()]
        handles += [Line2D([], [], color="#40454b", marker="D", linestyle="none", label="Single fit >1 h")]
        fig.supxlabel("Deep1B input rows (millions)", y=.156, fontsize=9)
        states = Counter(r["status"] for r in cases)
        counts = [f"{states[key]} {label.lower()}" for key, label in LABEL.items() if states[key]]
        caption = " • ".join(counts[:4]) + (" • see coverage report" if len(counts) > 4 else "")
        if any(r.get("graph_recall_target_met") is False for r in cases):
            caption += " • † recall below target"
        fig.text(.5, .113, caption, ha="center", va="center", fontsize=7.4, color="#525861")
        fig.legend(handles=handles, loc="lower center", frameon=False, ncol=3,
                   bbox_to_anchor=(.5, .007), fontsize=8)
        path = output / f"deep1b-{method}-scale.pdf"
        fig.savefig(path, metadata={"Title": f"Deep1B {method} workstation scaling",
                                   "Creator": "fastEmbedR replication", "CreationDate": None})
        plt.close(fig)
        yield path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", nargs=3, action="append", default=[],
                        metavar=("SITE", "PLAN_JSON", "RECEIPTS"))
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--receipts-only", action="store_true",
                        help="Trust an audited worker layout seal when its coordinate file was not exported")
    parser.add_argument("--accepted-renderer", type=Path,
                        help="Optional accepted replication/render-main-results.py for style, enables PDF output")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Allow a visibly partial figure for a method with audited measurements")
    args = parser.parse_args()
    inputs = [(site, (Path(plan), Path(root))) for site, plan, root in args.campaign]
    attempts, cells = collect(inputs, args.receipts_only)
    output = args.output
    output.mkdir(parents=False)
    counts = Counter(row["status"] for row in cells)
    partial = any(row["pending_count"] or row["status"] == "invalid_evidence" for row in cells)
    write_csv(output / "attempts.csv", attempts)
    write_csv(output / "cells.csv", cells)
    figures = []
    if args.accepted_renderer and (not partial or args.allow_partial):
        figures = list(render(cells, output, args.accepted_renderer))
    (output / "coverage.md").write_text(human_table(cells, partial, figures), encoding="utf-8")
    print(json.dumps({"figures": figures, "attempts": len(attempts), "cells": len(cells),
                      "counts": counts, "partial": partial}, sort_keys=True))


if __name__ == "__main__":
    main()
