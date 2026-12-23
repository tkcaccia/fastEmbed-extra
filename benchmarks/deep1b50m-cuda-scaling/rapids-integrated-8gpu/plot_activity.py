"""Render the observed utilization and simultaneous memory, in device order."""
from pathlib import Path
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from activity import profile


def draw(path, destination):
    profile(path)
    r = json.loads((path / "receipt.json").read_text())
    f = json.loads((path / "fit.json").read_text())
    a, b, c = [f[k] for k in ("fit_start", "preprocess_end", "fit_end")]
    groups = {}
    with (path / "samples.csv").open() as stream:
        for row in csv.DictReader(stream):
            t = float(row["monotonic_s"])
            if a <= t < c:
                values = groups.setdefault(t, {})
                values[row["uuid"]] = (int(row["util_pct"]), int(row["used_mib"]))
    t = np.array(sorted(groups))-a
    data = np.array([[groups[s][u] for u in r["gpus"]] for s in sorted(groups)])
    sec = np.r_[np.arange(0, c-a, 10), c-a]
    mean = np.column_stack([data[(t>=lo)&(t<hi),:,0].mean(0)
                            for lo, hi in zip(sec,sec[1:])])
    color = LinearSegmentedColormap.from_list("gpu",
        ["#f3f6f6","#bae3d7","#45b69c","#087f79","#143956"])
    ink = "#172f41"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,
                         "xtick.color":ink,"ytick.color":ink,
                         "axes.labelcolor":ink,"font.size":11})
    fig = plt.figure(figsize=(12.8,7.7),facecolor="white")
    fig.text(.089,.938,"GPU activity during the 50M Deep1B fit",fontsize=21,weight="bold")
    fig.text(.089,.891,"RAPIDS cuML 26.12   /   8 RTX PRO 6000 Blackwell GPUs   /   KNN and UMAP in one call",fontsize=12)
    heat = fig.add_axes([.09,.474,.802,.314])
    ax = fig.add_axes([.09,.166,.802,.217],sharex=heat)
    heat.pcolormesh(sec/60, np.arange(9)+.5, mean, cmap=color,
                    linewidth=0, vmin=0, vmax=100, rasterized=True)
    heat.set_ylim(8.5,.5)
    heat.set_yticks(np.arange(1,9))
    heat.set_ylabel("GPU",labelpad=10)
    heat.tick_params(labelbottom=False)
    heat.text(.01,1.042,"Preparation",transform=heat.transAxes,weight="bold")
    heat.text((b-a)/(c-a)+.005,1.042,"Layout",transform=heat.transAxes,weight="bold")
    cbax = fig.add_axes([.91,.474,.014,.314])
    cb = fig.colorbar(heat.collections[0],cax=cbax,ticks=[0,25,50,75,100])
    cb.ax.set_yticklabels(["0%","25%","50%","75%","100%"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0,pad=5,labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dfebee',linewidth=.8)
    ax.plot(t/60, data[:,:,1].sum(1)/1024,color="#305b89",lw=1.65)
    ax.fill_between(t/60,0,data[:,:,1].sum(1)/1024,color="#305b89",alpha=.1)
    ax.set_ylim(0,260)
    ax.set_yticks([0,60,120,180,240])
    ax.set_ylabel("Total VRAM (GiB)",labelpad=5)
    ax.set_xlabel("Elapsed fit time (minutes)",labelpad=8)
    ax.set_xticks(np.arange(0,24,2))
    ax.text(.015,.82,f"Peak {data[:,:,1].sum(1).max()/1024:.2f} GiB",transform=ax.transAxes,weight="bold",fontsize=10)
    for panel in (heat,ax):
        panel.set_xlim(0,(c-a)/60)
        panel.axvline((b-a)/60,ls="--",lw=1.5,c="#c2512f")
        panel.tick_params(length=0,pad=6)
        for spine in panel.spines.values():spine.set_visible(False)
    fig.text(.089,.047,"Colors show mean GPU utilization in 10-second intervals. The dashed line marks the end of preprocessing.",fontsize=10)
    fig.savefig(destination,dpi=150)
    plt.close(fig)


if __name__=="__main__":
    draw(Path(sys.argv[1]),Path(sys.argv[2]))
