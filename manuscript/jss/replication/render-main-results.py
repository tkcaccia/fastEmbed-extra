#!/usr/bin/env python3
"""Render the revised Deep1B scaling plots from the frozen evidence tables."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator


ROOT = Path(__file__).resolve().parent
SIZES = (1, 2, 5, 10, 20)
DEVICES = (1, 2, 4, 8)
METHODS = ("knn", "tsne", "umap")
BACKEND = {"cpu": ("#525861", "CPU (8 workers)"), "cuda": ("#005387", "CUDA"),
           "metal": ("#177660", "Metal")}
STORAGE = {"resident": ("o", "-", "Resident"),
           "file_backed": ("^", "--", "File-backed")}
METRICS = ("time_s", "host_gib", "cuda_gib")
SOURCE_COLUMNS = {"time_s": ("full_call_s", 1),
                  "host_gib": ("sampled_call_rss_kib", 2**20),
                  "cuda_gib": ("sampled_call_cuda_mib", 1024)}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "pdf.fonttype": 42, "axes.axisbelow": True})


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close_numeric(a, b):
    return math.isfinite(a) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def limits_from_repeats(point, runs):
    source = runs / point["source"]
    if point["evidence"] == "engineering":
        arms = json.loads(source.read_text())["repetitions"]["candidate"]
        return {"time_s": [float(arm["full_call"]) for arm in arms],
                "cuda_gib": [float(arm["sampled_device_mib"]) / 1024
                             for arm in arms]}
    if point["method"] != "knn":
        source = source.with_name("cells.csv")
    candidates = []
    for arm in read_csv(source):
        if any(arm[key] != point[key] for key in ("system", "backend", "storage")):
            continue
        if arm["status"] != "pass":
            continue
        if point["method"] == "knn":
            if arm["cagra_builder"] != "nn_descent":
                continue
        elif (arm["rows"] != point["input_rows"]
              or arm["dependency_sha256"] != point["graph_sha256"]
              or arm.get("parallel_activity", "").lower() == "true"):
            continue
        candidates.append(arm)
    if sorted(a["seed"] for a in candidates) != ["42", "43", "44"]:
        raise ValueError(f"Cannot verify seed range for {point}")
    return {key: [float(a[column]) / scale for a in candidates]
            for key, (column, scale) in SOURCE_COLUMNS.items()
            if point[key]}


def freeze_ranges(points, runs):
    for point in points:
        payload = limits_from_repeats(point, runs)
        if any(len(values) != 3 or not close_numeric(median(values), float(point[key]))
               for key, values in payload.items()):
            raise ValueError(f"Seed ranges disagree with the frozen median for {point}")
        result = dict(point)
        for key in METRICS:
            values = payload.get(key)
            result[f"{key}_min"] = min(values) if values else ""
            result[f"{key}_max"] = max(values) if values else ""
        yield result


def axis_style(ax, x_values):
    ax.set_xscale("log", base=2)
    ax.set_xticks(x_values, list(map(str, x_values)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(numticks=5))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", length=3)
    ax.grid(axis="y", color="#dce1e6", linewidth=0.7)


def complete_mac_size_cases(points, method):
    cases = [row for row in points
             if row["system"] == "Apple M3 Ultra" and row["method"] == method]
    expected = {(size * 10**6, backend, storage) for size in SIZES
                for backend in ("cpu", "metal") for storage in STORAGE}
    observed = {(int(row["input_rows"]), row["backend"], row["storage"])
                for row in cases}
    if len(cases) != len(expected) or observed != expected:
        raise ValueError(f"{method}: expected all 20 Mac size and route cells")
    for row in cases:
        if row["repeats"] != "3" or not row["graph_sha256"]:
            raise ValueError(f"{method}: a receipt needs three fits and a graph identity")
        for metric in METRICS[:2]:
            median = float(row[metric])
            lower = float(row[f"{metric}_min"])
            upper = float(row[f"{metric}_max"])
            if not 0 < lower <= median <= upper < math.inf:
                raise ValueError(f"{method}: invalid observed range for {metric}")
    return cases


def size_axis(ax, cases, metric):
    axis_style(ax, SIZES)
    for backend in ("cpu", "metal"):
        colour, _ = BACKEND[backend]
        for storage, (marker, style, _) in STORAGE.items():
            rows = sorted((row for row in cases if row["backend"] == backend
                           and row["storage"] == storage),
                          key=lambda row: int(row["input_rows"]))
            medians = [float(row[metric]) for row in rows]
            lower = [value - float(row[f"{metric}_min"])
                     for row, value in zip(rows, medians)]
            upper = [float(row[f"{metric}_max"]) - value
                     for row, value in zip(rows, medians)]
            ax.errorbar(SIZES, medians, yerr=[lower, upper], color=colour,
                        marker=marker, ls=style, lw=1, ms=4.3, elinewidth=.8,
                        capsize=1.8, zorder=3)


def save(fig, path):
    fig.savefig(path, metadata={"Creator": "fastEmbedR figure replay",
                               "CreationDate": None})
    plt.close(fig)


def render_sizes(points, output):
    tsne = complete_mac_size_cases(points, "tsne")
    umap = complete_mac_size_cases(points, "umap")
    for size in SIZES:
        hashes = {row["graph_sha256"] for row in tsne + umap
                  if int(row["input_rows"]) == size * 10**6}
        if len(hashes) != 1:
            raise ValueError(f"Mac {size}M fits must use a shared graph")
    for method, cases in (("tsne", tsne), ("umap", umap)):
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.85))
        for ax, metric, label in zip(axes, METRICS[:2],
                                     ("Time (s)", "Host RSS (GiB)")):
            size_axis(ax, cases, metric)
            ax.set_ylabel(label)
        legend = []
        for backend in ("cpu", "metal"):
            colour, device = BACKEND[backend]
            for storage, (marker, style, label) in STORAGE.items():
                if method == "umap" and backend == "metal" and storage == "file_backed":
                    device = "Metal + CPU"
                legend.append(Line2D([], [], color=colour, marker=marker,
                                     linestyle=style, label=f"{device} {label.lower()}"))
        fig.supxlabel("Deep1B input rows (millions)", y=.175, fontsize=9)
        fig.legend(handles=legend, loc="lower center", frameon=False, ncol=2,
                   bbox_to_anchor=(.52, .006), fontsize=8.3)
        fig.subplots_adjust(left=.115, right=.98, top=.965, bottom=.32, wspace=.33)
        save(fig, output / f"deep1b-{method}-scale.pdf")


def complete_gpu_fits(rows):
    completed_evidence = {"provider_log_replay", "provider_exit_recovery"}
    metrics = ("time_s", "peak_ram_gib", "peak_total_vram_gib", "peak_card_vram_gib")
    eligible = [row for row in rows if row["status"] == "pass"
                and row["terminal_evidence"] in completed_evidence]
    keys = {(row["implementation"], row["operation"], int(row["allocation"]))
            for row in eligible}
    expected = {(implementation, operation, allocation)
                for implementation in ("native", "nvidia")
                for operation in (*METHODS, "pca")
                for allocation in DEVICES}
    excluded = {("native", "pca", 1), ("native", "tsne", 1)}
    excluded.update(("nvidia", "tsne", allocation) for allocation in DEVICES)
    if (len(eligible) != len(keys) or keys != expected - excluded
            or any(row["hardware"] != "rtx-pro-6000"
                   or any(not math.isfinite(float(row[key])) or float(row[key]) <= 0
                          for key in metrics) for row in eligible)):
        raise ValueError("Resident GPU results do not match the completed-fit cohort")
    return eligible


def render_gpu(rows, output):
    rows = complete_gpu_fits(rows)
    metrics = (("time_s", "Time (s)"), ("peak_ram_gib", "Host RAM (GiB)"),
               ("peak_total_vram_gib", "Total VRAM (GiB)"),
               ("peak_card_vram_gib", "Card VRAM (GiB)"))
    tasks = (("knn", "KNN"), ("pca", "PCA"), ("tsne", "t-SNE"), ("umap", "UMAP"))
    series = (("native", "#005387", "fastEmbedR and faissR"),
              ("nvidia", "#8d406b", "RAPIDS cuVS and cuML"))
    fig, axes = plt.subplots(4, 4, figsize=(6.5, 6.9), sharey="row", sharex=True)
    for row_number, (key, label) in enumerate(metrics):
        for column, (operation, title) in enumerate(tasks):
            ax = axes[row_number, column]
            axis_style(ax, DEVICES)
            ax.set_xlim(.83, 9.4)
            if row_number == 0:
                ax.set_title(title)
            if column == 0:
                ax.set_ylabel(label)
            if row_number == 0 and operation == "tsne":
                ax.text(.5, .20, "cuML, 1 GPU:\ndevice memory limit", ha="center",
                        va="center", color="0.32", fontsize=7.3, transform=ax.transAxes)
            for implementation, colour, _ in series:
                completed = {int(r["allocation"]): r for r in rows
                             if r["implementation"] == implementation
                             and r["operation"] == operation}
                values = [float(completed[g][key]) if g in completed else math.nan
                          for g in DEVICES]
                ax.plot(DEVICES, values, color=colour, marker="o", ms=4,
                        lw=1, ls="-" if implementation == "native" else "--")
    handles = [Line2D([], [], color=colour, marker="o", label=label,
                      linestyle="-" if backend == "native" else "--")
               for backend, colour, label in series]
    fig.legend(handles=handles, loc="lower center", frameon=False, ncol=2,
               bbox_to_anchor=(.52, .012), fontsize=8.1)
    fig.supxlabel("Allocated RTX PRO 6000 GPUs", y=.082, fontsize=9)
    fig.subplots_adjust(left=.12, right=.985, top=.945, bottom=.15, wspace=.28, hspace=.34)
    save(fig, output / "resident-gpu-scale.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-runs", type=Path,
                        help="Rebuild the three-seed range table from companion case records")
    arguments = parser.parse_args()
    points = read_csv(ROOT / "deep1b-five-size-points.csv")
    range_table = ROOT / "deep1b-five-size-ranges.csv"
    if arguments.archived_runs:
        ranges = list(freeze_ranges(points, arguments.archived_runs))
        with range_table.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(ranges[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(ranges)
    ranges = read_csv(range_table)
    if points != [{key: row[key] for key in points[0]} for row in ranges]:
        raise ValueError("Range data do not match the frozen plotted-case ledger")
    gpu = read_csv(ROOT / "figure4-resident-rtx.csv")
    figures = ROOT.parent / "figures"
    render_sizes(ranges, figures)
    render_gpu(gpu, figures)


if __name__ == "__main__":
    main()
