"""Replay article Figure 1 from the verified Deep1B histograms."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


def load_grid(method, metadata_path, grid_path, coordinate_digest):
    metadata = json.loads(metadata_path.read_text())
    if (metadata["method"] != method or metadata["status"] != "verified_full_extent"
            or metadata["sampling"] or metadata["coordinate_sha256"] != coordinate_digest
            or metadata["grid_dtype"] != "little-endian uint64"):
        raise ValueError(f"Incorrect {method} metadata")
    raw = gzip.decompress(grid_path.read_bytes())
    side = metadata["bins_per_axis"]
    digest = hashlib.sha256(raw).hexdigest()
    if side != 1024 or len(raw) != side * side * 8 or digest != metadata["grid_sha256"]:
        raise ValueError(f"Invalid {method} histogram identity")
    counts = np.frombuffer(raw, dtype="<u8").reshape(side, side)
    if (int(counts.sum(dtype=np.uint64)) != 10**9 or metadata["points_counted"] != 10**9
            or int(counts.max()) != metadata["max_bin_count"]):
        raise ValueError(f"Incorrect {method} row count or maximum bin occupancy")
    return counts, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    evidence = Path(__file__).resolve().parent
    receipt = json.loads((evidence / "fit-receipts.json").read_text())

    panels = []
    for method, label, expected_job in [("tsne", "(a) t-SNE", 1752663),
                                        ("umap", "(b) UMAP", 1753430)]:
        fit = receipt["cases"][method]
        if fit["status"] != "verified" or fit["fit_job"] != expected_job:
            raise ValueError(f"Incorrect {method} terminal fit")
        counts, meta = load_grid(method, evidence / f"{method}-grid.json",
                                 evidence / f"{method}-grid.u64.gz", fit["layout_sha256"])
        if meta["coordinate_bytes"] != fit["layout_bytes"]:
            raise ValueError(f"{method} histogram and terminal fit differ")
        panels.append((label, expected_job, counts, meta))
    low = np.log10(2)
    high = np.log10(1 + max(meta["max_bin_count"] for _, _, _, meta in panels))
    norm = Normalize(low, high)
    palette = plt.get_cmap("viridis").copy()
    palette.set_bad("white")
    plt.rcParams.update({"font.family": "DejaVu Serif", "pdf.fonttype": 42})
    width, height = 6.65, 3.72
    panel_width = .47
    panel_height = panel_width * width / height
    fig = plt.figure(figsize=(width, height), facecolor="white")
    for left, (label, _, counts, metadata) in zip((.018, .512), panels):
        ax = fig.add_axes([left, .121, panel_width, panel_height])
        values = np.ma.masked_where(counts == 0, np.log10(1.0 + counts))
        density = ax.imshow(values, origin="lower", extent=metadata["rendered_extent"],
                            norm=norm, cmap=palette, aspect="equal", interpolation="none")
        ax.set_axis_off()
        fig.text(left, .986, label, fontsize=10.25, va="top", fontweight="semibold")

    legend_ax = fig.add_axes([.294, .094, .412, .017])
    legend = fig.colorbar(density, cax=legend_ax, orientation="horizontal", ticks=range(1, 7))
    legend.outline.set_visible(False)
    legend.ax.tick_params(labelsize=7.5, length=2, width=.45, pad=1.2)
    legend.set_label(r"$\log_{10}(1 + \mathrm{rows\ per\ bin})$", fontsize=8, labelpad=2)
    fig.savefig(args.output / "figure-1-deep1b-layouts.pdf", dpi=300,
                metadata={"Title": "Figure 1. Deep1B one-billion-row embeddings",
                          "CreationDate": None, "ModDate": None})
    fig.savefig(args.output / "figure-1-deep1b-layouts.png", dpi=300)
    plt.close(fig)

    report = {
        "panels": [{
            "label": label,
            "slurm_fit_job_id": job,
            "slurm_render_job_id": meta["slurm_job_id"],
            "coordinate_sha256": meta["coordinate_sha256"],
            "grid_sha256": meta["grid_sha256"],
            "rows_counted": meta["points_counted"],
            "max_bin_count": meta["max_bin_count"],
            "bins_per_axis": meta["bins_per_axis"],
            "full_extent_rendered": meta["rendered_extent"],
        } for label, job, _, meta in panels],
        "common_scale": "log10(1 + rows per bin)",
        "common_scale_limits": [float(low), float(high)],
        "independent_full_coordinate_extents": True,
        "sampling": False,
    }
    (args.output / "figure-1-audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
