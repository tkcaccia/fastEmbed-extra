"""Axis, typography and route marks shared with the manuscript."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator


BACKEND = {"cpu": ("#525861", "CPU (8 workers)"), "cuda": ("#005387", "CUDA"),
           "metal": ("#177660", "Metal")}
STORAGE = {"resident": ("o", "-", "Resident"),
           "file_backed": ("^", "--", "File-backed")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "pdf.fonttype": 42, "axes.axisbelow": True})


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
