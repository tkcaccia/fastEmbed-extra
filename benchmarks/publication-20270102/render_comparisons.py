"""Replay Figures 4, 5 and S2 from the three-fit ranges or single timings."""

import argparse
from pathlib import Path
import sys

from verify import ROOT, summary

JSS = ROOT.parents[1] / "manuscript" / "jss"
sys.path.insert(0, str(JSS / "analysis"))
sys.path.insert(0, str(JSS / "replication"))
from comparator_order import order_inputs
import render_table_s2_figures as figure


def draw(output):
    rows = summary("cpu-comparison", 154, "dataset", "method")
    datasets = order_inputs(sorted({r["dataset"] for r in rows}))
    results = {}
    for row in rows:
        status = row["status"]
        group, times = [], []
        if status == "pass":
            # The plotted center and endpoints are order statistics, not seed labels.
            times = [float(row[k]) for k in ("minimum_seconds", "reported_seconds", "maximum_seconds")]
        elif status == "single_repetition":
            times = [float(row["reported_seconds"])]
        elif status == "incomplete":
            group = [{"disposition": "fit_time_limit"}]
        else:
            raise ValueError(f"Unknown outcome {status}")
        results[row["dataset"], row["method"]] = row, group, times
    output.mkdir(parents=True, exist_ok=True)
    figure.matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    for family in ("pca", "tsne", "umap"):
        figure.draw(output / f"comparative-cpu-{family}", family, datasets, results,
                    "", publication=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    draw(parser.parse_args().directory)
