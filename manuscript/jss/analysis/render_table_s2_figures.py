#!/usr/bin/env python3
"""Draw CPU comparison panels. The standalone CLI keeps the historical numbering."""

import argparse
from collections import defaultdict
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from render_ada_timing_figures import (
    DISPLAY, FAMILY_NAMES, INK, METHOD_COLORS, MUTED, PANELS, RULE, SCOPE_MARKERS,
    SCOPES, TIMED_STATUSES, matplotlib, ordered_datasets, plt, read_csv, Line2D,
    NullLocator,
)

FIGURES = {"tsne": 2, "umap": 3, "pca": 8}
SEEDS = {"42", "43", "44"}
ACTIVE = {"COMPLETING", "CONFIGURING", "RUNNING", "SIGNALING", "STAGE_OUT"}
WAITING = {"", "PENDING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "RESIZING", "SUSPENDED"}
TIME_STATUS = {
    "timeout": "Fit timeout", "fit_time_limit": "2 h limit",
    "fit_budget_exceeded": "2 h limit", "scheduler_timeout": "Slurm timeout",
    "process_timeout": "Process timeout", "legacy_process_timeout": "Process timeout",
    "memory_limit": "RAM limit", "recall_miss": "Recall miss",
    "unsupported": "Unsupported", "unavailable": "Unavailable",
    "audit_failed": "Audit failed", "missing_receipt": "Missing receipt",
    "failed": "Fit failed", "killed_unclassified": "Terminated",
    "cancelled": "Cancelled", "blocked_by_qualification": "Qualification blocked",
    "not_run_replication_policy": "Policy skip",
}
UNCLOSED = {"pending", "running", "awaiting_receipt"}


def disposition(seed, interim):
    status = seed.get("completion_disposition") or seed["status"]
    if status == "pass":
        return status
    scheduler = seed.get("scheduler_state", "").split("+", 1)[0]
    if interim and status in {"missing_receipt", "pending"}:
        if scheduler in ACTIVE:
            return "running"
        if scheduler in WAITING:
            return "pending"
        if scheduler == "COMPLETED":
            return "awaiting_receipt"
    if interim and status in UNCLOSED:
        return status
    if status not in TIME_STATUS:
        raise ValueError(f"Unknown seed disposition {status!r}")
    return status


def load_rerun(directory, interim):
    cells = read_csv(directory / "method-cells.csv")
    datasets = list(dict.fromkeys(row["dataset"] for row in cells))
    scopes = {m: SCOPES[s] for panel in PANELS.values() for s, methods in panel for m in methods}
    expected = {(d, m) for d in datasets for m in scopes}
    by_seed = defaultdict(dict)
    for row in read_csv(directory / "completion-audit.csv"):
        key, seed = (row["dataset"], row["method"]), row["seed"]
        if seed in by_seed[key]:
            raise ValueError(f"Duplicate seed {seed} for {key}")
        by_seed[key][seed] = dict(row, disposition=disposition(row, interim))
    if len(datasets) != 11 or by_seed.keys() != expected or len(cells) != len(expected):
        raise ValueError("The figure input must cover the 11 datasets and all Table S2 methods.")

    results = {}
    for cell in cells:
        key = cell["dataset"], cell["method"]
        group = by_seed[key]
        if key in results or group.keys() != SEEDS:
            raise ValueError(f"Duplicate cell or unexpected seeds for {key}")
        ordered = [group[seed] for seed in sorted(SEEDS)]
        good = [row for row in ordered if row["disposition"] == "pass"]
        times = [float(row["seconds"]) for row in good]
        if len(times) != int(cell["passing_seeds"]) or any(
            not isfinite(t) or not 0 < t <= 7200 for t in times
        ):
            raise ValueError(f"Invalid eligible seed count or time for {key}")
        if cell["status"] in TIMED_STATUSES:
            if cell["timing_scope"] != scopes[cell["method"]]:
                raise ValueError(f"Unexpected timing scope for {key}")
            if cell["status"] == "pass":
                valid = len(times) == 3 and isclose(median(times), float(cell["median_seconds"]))
            else:
                valid = (
                    cell["status"] == "single_repetition"
                    and len(times) == 1 and good[0]["seed"] == "42" and times[0] > 3600
                    and sum(r["disposition"] == "not_run_replication_policy" for r in ordered) == 2
                    and isclose(times[0], float(cell["observed_seconds"]))
                )
            if not valid:
                raise ValueError(f"Method-cell summary disagrees with its seed audit for {key}")
        elif len(times) == 3 and cell["status"] != "mismatched":
            raise ValueError(f"Three passing seeds lack an eligible cell for {key}")
        results[key] = cell, ordered, times
    if results.keys() != expected:
        raise ValueError("Missing method cells")
    return datasets, results


def note(cell, group):
    if cell["status"] == "mismatched":
        return "Unmatched fits"
    states = {r["disposition"] for r in group if r["disposition"] != "pass"}
    text = [
        TIME_STATUS[s] for s in sorted(states - UNCLOSED)
    ]
    if "running" in states:
        text.append("Running")
    elif states & UNCLOSED:
        text.append("Pending audit" if "awaiting_receipt" in states else "Pending")
    suffix = " + ".join(dict.fromkeys(text))
    count = cell["passing_seeds"]
    if count != "0":
        suffix = f"{count}/3 · {suffix}"
    return suffix or "No eligible timing"


def draw(output, family, datasets, results, snapshot, publication=False):
    methods = [(scope, method) for scope, group in PANELS[family] for method in group]
    entries = [results[d, method] for d in datasets for _, method in methods]
    visible = sum(cell["status"] in TIMED_STATUSES for cell, _, _ in entries)
    show_notes = visible != len(entries)
    fig, axis = plt.subplots(figsize=(10.6, 6.6), facecolor="white")
    fig.subplots_adjust(left=.162, right=.585 if show_notes else .97,
                        top=.842 if publication else .767, bottom=.158)
    axis.set_prop_cycle(color=METHOD_COLORS)
    axis.set_xscale("log")
    axis.xaxis.set_minor_locator(NullLocator())
    # The initial snapshot can have no eligible point in a plot.
    if not visible:
        axis.set_xlim(.1, 10000)
    axis.set_ylim(len(datasets) - .5, -.5)
    axis.set_yticks(range(len(datasets)), [DISPLAY.get(d, d) for d in datasets])
    axis.set_xlabel("Elapsed time (s, logarithmic scale)", color=INK)
    axis.tick_params(axis="y", length=0, pad=6, labelsize=9, labelcolor=INK)
    axis.tick_params(axis="x", length=3, labelsize=9, labelcolor=INK)
    axis.grid(axis="x", color="#e2e7ec", linewidth=.7)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(RULE)
    for i in range(len(datasets)):
        if i % 2 == 0:
            axis.axhspan(i - .5, i + .5, color="#f2f5f7", linewidth=0, zorder=0)

    handles = []
    for j, (scope, method) in enumerate(methods):
        color, marker = METHOD_COLORS[j], SCOPE_MARKERS[scope]
        handles.append(Line2D([], [], marker=marker, color=color, linestyle="none",
                              label=f"{DISPLAY[method]} · {scope}", markersize=5))
        for i, dataset in enumerate(datasets):
            cell, _, times = results[dataset, method]
            if cell["status"] not in TIMED_STATUSES:
                continue
            center = median(times)
            single = cell["status"] != "pass"
            y = i + (j - (len(methods) - 1) / 2) * .112
            if single:
                axis.plot(center, y, marker="D", markerfacecolor="none",
                          markeredgecolor=color, markersize=8.4,
                          markeredgewidth=.85, linestyle="none")
            axis.errorbar(center, y,
                          xerr=None if single else [[center - min(times)], [max(times) - center]],
                          fmt=marker, color=color, markerfacecolor=color,
                          markersize=4.5, linewidth=1.0, capsize=2)

    if show_notes:
        axis.text(1.035, 1.014, "Cells without eligible timing",
                  transform=axis.transAxes, fontsize=8.5, weight="semibold", color=MUTED)
        for i, dataset in enumerate(datasets):
            notes = defaultdict(list)
            for _, method in methods:
                cell, group, _ = results[dataset, method]
                if cell["status"] not in TIMED_STATUSES:
                    notes[note(cell, group)].append(DISPLAY[method])
            if len(notes) > 2:
                lines = ["; ".join(f"{len(names)} {text}" for text, names in notes.items())]
            else:
                lines = []
                for text, names in notes.items():
                    label = ", ".join(names)
                    if len(names) == len(methods):
                        label = f"All {len(methods)} methods"
                    elif len(label) > 56:
                        label = f"{len(names)} methods"
                    lines.append(f"{label} · {text}")
            for j, line in enumerate(lines):
                axis.text(1.035, i + (j - (len(lines) - 1) / 2) * .35,
                          line, transform=axis.get_yaxis_transform(),
                          fontsize=7.6, va="center", color=MUTED)

    if not publication:
        fig.text(.162, .968, f"Figure {FIGURES[family]}  |  {FAMILY_NAMES[family]} on four CPU cores",
                 fontsize=15, weight="semibold", color=INK, va="top")
        fig.text(.162, .929, f"{snapshot}  ·  {visible}/{len(entries)} eligible method × data set cells",
                 fontsize=9, color=MUTED, va="top")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.154, .975 if publication else .900),
               frameon=False, ncol=2, fontsize=8.2, handletextpad=.35,
               columnspacing=1.2, borderaxespad=0)
    key = "Point and whisker show median and range across three seeds."
    if any(cell["status"] in TIMED_STATUSES and cell["status"] != "pass"
           for cell, _, _ in entries):
        key += " A diamond surrounds an eligible single long fit."
    fig.text(.162, .045, key, color=MUTED, fontsize=8.2)
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    if not publication:
        fig.savefig(output.with_suffix(".png"), dpi=180)
    plt.close(fig)


def write_plot_ledger(path, datasets, results):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("figure", "row", "dataset", "method", "timing_scope", "status",
                         "time_seconds", "seed_42_seconds", "seed_43_seconds",
                         "seed_44_seconds", "outcome", "recall_unmeasured_seeds"))
        for family, number in FIGURES.items():
            for i, d in enumerate(ordered_datasets(family, datasets, results), 1):
                for scope, methods in PANELS[family]:
                    for method in methods:
                        cell, group, times = results[d, method]
                        timed = cell["status"] in TIMED_STATUSES
                        writer.writerow((number, i, d, method, SCOPES[scope], cell["status"],
                                         median(times) if timed else "",
                                         *(s["seconds"] if s["disposition"] == "pass" else "" for s in group),
                                         "Eligible" if timed else note(cell, group),
                                         cell["recall_unmeasured_seeds"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interim", action="store_true")
    parser.add_argument("--snapshot", default="")
    args = parser.parse_args()
    datasets, results = load_rerun(args.audit, args.interim)
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    args.output.mkdir(parents=True, exist_ok=True)
    label = "Ada Table S2 interim audit" if args.interim else "Ada Table S2 terminal audit"
    snapshot = f"{label} · {args.snapshot}" if args.snapshot else label
    for family, number in FIGURES.items():
        draw(args.output / f"figure-{number}-{family}", family,
             ordered_datasets(family, datasets, results), results, snapshot)
    write_plot_ledger(args.output / "plotted-cells.csv", datasets, results)


if __name__ == "__main__":
    main()
