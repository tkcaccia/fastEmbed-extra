"""Render elapsed-time distributions from the terminal Ada CPU timing audit."""

import argparse
from collections import defaultdict
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator


JSS = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT = (JSS.parents[1] / "communication/runs"
                 / "20261126-jss-ada-cpu-terminal-a46")
PANELS = {
    "pca": (
        ("R public calls", ("fastembedr_pca", "irlba_pca")),
        ("Python direct fits", ("sklearn_pca",)),
    ),
    "tsne": (
        ("R public calls", ("fastembedr_tsne", "fitsne")),
        ("R workflow + PCA", ("rtsne",)),
        ("Python direct fits", ("sklearn_tsne", "python_opentsne")),
    ),
    "umap": (
        ("R public calls", ("fastembedr_umap", "fastembedr_umap_binary",
                            "uwot", "uwot_fast_sgd", "r_umap")),
        ("Python direct fits", ("python_umap",)),
    ),
}
DISPLAY = {
    "fastembedr_pca": "fastEmbedR", "irlba_pca": "irlba",
    "sklearn_pca": "scikit-learn", "fastembedr_tsne": "fastEmbedR",
    "fitsne": "FIt-SNE", "rtsne": "Rtsne", "sklearn_tsne": "scikit-learn",
    "python_opentsne": "openTSNE", "fastembedr_umap": "fastEmbedR",
    "fastembedr_umap_binary": "fastEmbedR (binary)", "uwot": "uwot",
    "uwot_fast_sgd": "uwot (fast SGD)", "r_umap": "umap (R)",
    "python_umap": "umap-learn",
    "COIL20": "COIL-20", "FashionMNIST": "Fashion-MNIST",
    "FlowRepository_FR-FCM-ZYRM_files": "FlowRepository",
    "imagenet": "ImageNet", "Macosko2015_retina": "Macosko retina",
    "TabulaMuris": "Tabula Muris",
}
SCOPES = {"R public calls": "R_public_fit", "R workflow + PCA": "R_workflow_fit",
          "Python direct fits": "direct_Python_fit"}
OUTCOME_LABELS = {
    "timeout": "Timed out at 2 h", "fit_budget_exceeded": "Exceeded 2 h",
    "failed": "Memory limit", "not_run_replication_policy": "Incomplete",
    "recall_miss": "Recall below target", "unavailable": "Unavailable",
    "unsupported": "Unsupported",
}
METHOD_COLORS = ("#162c46", "#11756b", "#a34414", "#624690", "#176da3", "#916300")
SCOPE_MARKERS = {"R public calls": "o", "R workflow + PCA": "s",
                 "Python direct fits": "^"}
TABLE_SCOPES = {"R public calls": "R public calls",
                "R workflow + PCA": "R call + PCA",
                "Python direct fits": "Direct Python fits"}
FAMILY_NAMES = {"pca": "PCA", "tsne": "t-SNE", "umap": "UMAP"}
TIMED_STATUSES = ("pass", "single_repetition", "shown_long_observation")
TIMING_SCOPES = {method: SCOPES[scope] for panel in PANELS.values()
                 for scope, methods in panel for method in methods}
INK = "#202a33"
MUTED = "#4c5965"
RULE = "#ccd4dc"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_acknowledged_outcome(row):
    status = row["status"]
    disposition = row["completion_disposition"]
    if status == "failed" and disposition != "memory_limit":
        raise ValueError(f"Unclassified failed seed: {row}")
    if status == "timeout" and (disposition, row["selected_fit_limit_s"]) != (
            "fit_time_limit", "7200"):
        raise ValueError(f"Missing two-hour fit timeout receipt: {row}")
    if status == "fit_budget_exceeded":
        seconds = float(row["seconds"])
        if disposition != "fit_time_limit" or not isfinite(seconds) or seconds <= 7200:
            raise ValueError(f"Invalid recorded fit above the two-hour limit: {row}")
    if status not in ("pass", *OUTCOME_LABELS):
        raise ValueError(f"Unknown audit status: {row}")


def load_audit(directory):
    cells = read_csv(directory / "method-cells.csv")
    datasets = list(dict.fromkeys(row["dataset"] for row in cells))
    expected = {(dataset, method) for dataset in datasets
                for scopes in PANELS.values() for _, methods in scopes for method in methods}
    grouped = defaultdict(list)
    for row in read_csv(directory / "completion-audit.csv"):
        check_acknowledged_outcome(row)
        grouped[row["dataset"], row["method"]].append(row)
    if len(datasets) != 11 or grouped.keys() != expected or len(cells) != len(expected):
        raise ValueError("The terminal ledger does not cover all eleven data sets and methods.")

    results = {}
    for cell in cells:
        key = (cell["dataset"], cell["method"])
        group = grouped[key]
        if key in results or len(group) != 3 or {row["seed"] for row in group} != {"42", "43", "44"}:
            raise ValueError(f"Duplicate method or missing seed for {key}.")
        times = sorted(float(row["seconds"]) for row in group if row["status"] == "pass")
        if (len(times) != int(cell["passing_seeds"])
                or any(not isfinite(t) or not 0 < t <= 7200 for t in times)):
            raise ValueError(f"Invalid eligible seed timings for {key}.")
        if cell["status"] == "pass":
            if len(times) != 3 or not isclose(median(times), float(cell["median_seconds"])):
                raise ValueError(f"Median does not match the eligible seed timings for {key}.")
        elif cell["status"] == "single_repetition":
            if (len(times) != 1 or not isclose(times[0], float(cell["observed_seconds"]))
                    or sum(row["status"] == "not_run_replication_policy" for row in group) != 2):
                raise ValueError(f"The single fit has no matching repetition-policy receipt for {key}.")
        elif cell["status"] not in ("incomplete", "recall_miss", "unavailable", "mismatched"):
            raise ValueError(f"Unclassified method cell for {key}.")
        if int(cell["recall_misses"]) != sum(row["status"] == "recall_miss" for row in group):
            raise ValueError(f"Recall status differs between the method and seed ledgers for {key}.")
        missing = {row["status"] for row in group if row["status"] != "pass"}
        if (cell["status"] in ("incomplete", "single_repetition") and times
                and all(value > 3600 for value in times)
                and "not_run_replication_policy" in missing
                and missing <= {"not_run_replication_policy", "timeout", "fit_budget_exceeded"}):
            first = min((row for row in group if row["status"] == "pass"),
                        key=lambda row: int(row["seed"]))
            # Keep the adjudicated seed ledger and its method-group status intact.
            cell = dict(cell, status="shown_long_observation",
                        timing_scope=TIMING_SCOPES[cell["method"]])
            times = [float(first["seconds"])]
        results[key] = (cell, group, times)
    return datasets, results


def ordered_datasets(family, datasets, results):
    anchor = f"fastembedr_{family}"

    def order(dataset):
        cell, _, times = results[dataset, anchor]
        eligible = cell["status"] in TIMED_STATUSES
        return (median(times) if eligible else float("inf"), dataset)

    return sorted(datasets, key=order)


def outcome(cell, group):
    if cell["status"] == "mismatched":
        return "Unmatched fit"
    missing = {row["status"] for row in group if row["status"] != "pass"}
    if len(missing) == 1:
        return OUTCOME_LABELS[missing.pop()]
    if missing <= {"timeout", "fit_budget_exceeded"}:
        return "2 h fit limit"
    if missing <= {"failed", "fit_budget_exceeded", "timeout"}:
        return "2 h or memory limit"
    if "recall_miss" in missing:
        return OUTCOME_LABELS["recall_miss"]
    return "Incomplete"


def timing_value(cell, group, times):
    if cell["status"] == "pass":
        return f"{median(times):.3f}"
    if cell["status"] in ("single_repetition", "shown_long_observation"):
        return f"{times[0]:.3f}" + r"$^{\dagger}$"
    label = outcome(cell, group)
    return r"\shortstack[r]{" + label.replace("at 2 h", r"\\at 2 h").replace("or memory", r"or\\memory") + "}"


def draw_figure(output, family, datasets, results):
    methods = [(scope, method) for scope, group in PANELS[family] for method in group]
    has_missing = any(results[d, m][0]["status"] not in TIMED_STATUSES
                      for d in datasets for _, m in methods)
    fig, axis = plt.subplots(figsize=(8.6, 5.4), facecolor="white")
    fig.subplots_adjust(left=.175, right=.70 if has_missing else .97,
                        top=.76, bottom=.155)
    axis.set_xscale("log")
    axis.xaxis.set_minor_locator(NullLocator())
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
        color = METHOD_COLORS[j]
        marker = SCOPE_MARKERS[scope]
        label = DISPLAY[method]
        handles.append(Line2D([], [], marker=marker, color=color, linestyle="none",
                              label=f"{label} · {scope}", markersize=5))
        for i, dataset in enumerate(datasets):
            cell, _, times = results[dataset, method]
            if cell["status"] not in TIMED_STATUSES:
                continue
            if cell["timing_scope"] != SCOPES[scope]:
                raise ValueError(f"Unexpected timing scope for {dataset} / {method}.")
            center = median(times)
            single = cell["status"] != "pass"
            y = i + (j - (len(methods) - 1) / 2) * .11
            if single:
                axis.plot(center, y, marker="D", markerfacecolor="none",
                          markeredgecolor=color, markersize=8.4,
                          markeredgewidth=.85, linestyle="none")
            axis.errorbar(center, y,
                          xerr=None if single else [[center - min(times)], [max(times) - center]],
                          fmt=marker, color=color,
                          markerfacecolor="white" if int(cell["recall_unmeasured_seeds"]) else color,
                          markersize=4.5, linewidth=1.0, capsize=2)

    if has_missing:
        axis.text(1.035, 1.018, "Fit and resource limits",
                  transform=axis.transAxes, fontsize=8.2, color=MUTED)
    for i, dataset in enumerate(datasets):
        notes = defaultdict(list)
        for scope, method in methods:
            cell, group, _ = results[dataset, method]
            if cell["status"] not in TIMED_STATUSES:
                notes[outcome(cell, group)].append(DISPLAY[method])
            elif cell["status"] == "shown_long_observation" and any(
                    row["status"] == "fit_budget_exceeded" for row in group):
                notes["Another seed exceeded 2 h"].append(DISPLAY[method])
        axis.text(1.035, i, "\n".join(
            f"{', '.join(names)} · {label}" for label, names in notes.items()),
            transform=axis.get_yaxis_transform(), fontsize=8, va="center",
            color=MUTED, linespacing=1.05)

    fig.text(.175, .962, f"{FAMILY_NAMES[family]} on four CPU cores",
             fontsize=15, weight="semibold", color=INK, va="top")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.165, .901),
               frameon=False, ncol=2, fontsize=8.2, handletextpad=.35,
               columnspacing=1.2, borderaxespad=0)
    key = "Point and whisker show median and range across three seeds."
    if family != "pca":
        key += "\nDiamond outline marks the first eligible long fit. Open centre indicates unmeasured recall."
    fig.text(.175, .062, key, color=MUTED, fontsize=8.2, va="top")
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def write_table(output, datasets, results):
    end = r" \\"
    lines = [r"\begin{table}[p]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{2pt}",
             r"\caption{Elapsed seconds for resident CPU fits on four bound Intel Xeon Gold 6442Y cores.",
             r"The memory allocation was 64,000~MiB (62.50~GiB). Timing eligibility required a fit within 7,200~s.",
             r"Values are three-seed medians. Daggers mark the first eligible seed in long-fit groups.",
             r"The companion ledger gives seed-level timings, outcomes, and recall audits.}",
             r"\label{tab:ada-cpu-workflow}"]
    for panel, (family, scopes) in zip("ABC", PANELS.items()):
        methods = [m for _, group in scopes for m in group]
        lines += [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l"
                  + "r" * len(methods) + r"@{}}", r"\toprule",
                  rf"\multicolumn{{{len(methods) + 1}}}{{@{{}}l}}{{\textbf{{{panel}. {FAMILY_NAMES[family]}}}}}" + end]
        heading = [""] + [rf"\multicolumn{{{len(group)}}}{{c}}{{{TABLE_SCOPES[scope]}}}"
                          for scope, group in scopes]
        lines.append(" & ".join(heading) + end)
        start = 2
        for _, group in scopes:
            stop = start + len(group) - 1
            lines.append(rf"\cmidrule(lr){{{start}-{stop}}}")
            start = stop + 1
        lines.append(" & ".join(["Data set"] + [
            r"\shortstack[r]{" + DISPLAY[m].replace(" (", r"\\(") + "}"
            for m in methods]) + end)
        lines.append(r"\midrule")
        for dataset in ordered_datasets(family, datasets, results):
            lines.append(" & ".join([DISPLAY.get(dataset, dataset)] + [
                timing_value(*results[dataset, method]) for method in methods]) + end)
        lines.extend((r"\bottomrule", r"\end{tabular*}", r"\par\smallskip"))
    lines += [r"\begin{minipage}{\textwidth}\footnotesize",
              r"The \pkg{Rtsne} workflow includes PCA initialization. Compare timings within equivalent scopes.",
              r"The one-hour repetition rule applies to daggered entries. One additional \pkg{uwot} fit exceeded 2~h.",
              r"\emph{2~h fit limit} includes timed-out fits and historical fits that finished after the cutoff.",
              r"\emph{2~h or memory limit} indicates different limits across seeds.",
              r"\end{minipage}", r"\end{table}"]
    output.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--output", type=Path, default=JSS / "figures")
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    datasets, results = load_audit(args.audit)
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    args.output.mkdir(parents=True, exist_ok=True)
    for family in PANELS:
        draw_figure(args.output / f"ada_cpu_timing_{family}.pdf", family,
                    ordered_datasets(family, datasets, results), results)
    if args.table:
        write_table(args.table, datasets, results)


if __name__ == "__main__":
    main()
