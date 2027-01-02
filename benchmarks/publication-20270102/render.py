"""Draw the two pairs of density panels from aggregate counts only."""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FixedLocator

from verify import read_grid


def panel(method):
    counts, extent = read_grid(method + '-grid', 8, 1024, 10**9)
    return np.asarray(counts).reshape(1024, 1024), extent


def billion(out):
    panels=[panel(m) for m in ('tsne','umap')]
    zmax=max(int(counts.max()) for counts,extent in panels)
    norm=Normalize(np.log10(2.),np.log10(1.+zmax))
    color=plt.get_cmap('viridis').copy()
    color.set_bad('white')
    plt.rcParams.update({'font.family':'DejaVu Serif','pdf.fonttype':42})
    w,h=6.65,3.77
    fig=plt.figure(figsize=(w,h),facecolor='white')
    for x,label,(counts,extent) in zip([.015,.516],['(a) t-SNE','(b) Fuzzy UMAP'],panels):
        ax=fig.add_axes([x,.115,.468,.468*w/h])
        z=np.ma.masked_where(counts==0,np.log10(1.+counts))
        im=ax.imshow(z,cmap=color,norm=norm,origin='lower',extent=extent,
                     interpolation='none',aspect='equal')
        ax.set_axis_off()
        fig.text(x+.234,.99,label,ha='center',va='top',fontsize=10.5,fontweight='semibold')
    bar=fig.colorbar(im,cax=fig.add_axes([.278,.086,.444,.019]),orientation='horizontal',
                     ticks=FixedLocator([1,2,3,4,5]))
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7.7,length=2,width=.45,pad=1.1)
    bar.set_label(r"$\log_{10}(1 + \mathrm{rows\ per\ bin})$",fontsize=8,labelpad=1.8)
    fig.savefig(out,dpi=320,metadata={'Title':'Deep1B on CUDA, all one billion observations','ModDate':None,'CreationDate':None})
    plt.close(fig)


def imagenet(out):
    rows = 1_281_167
    panels = [read_grid(f"imagenet-k{k}", 4, 600, rows) for k in (30, 90)]
    bound = panels[0][1][1]
    if any(extent != [-bound, bound, -bound, bound] for _, extent in panels):
        raise ValueError("ImageNet panels must have a common square extent")
    densities = [np.asarray(array, dtype=float).reshape(600, 600) for array, _ in panels]
    scale = Normalize(0, max(float(np.log10(1 + density.max())) for density in densities))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), layout="constrained")
    fig.suptitle("ImageNet t-SNE on 40 CPU cores", weight="bold", fontsize=16)
    for ax, density, k in zip(axes, densities, (30, 90)):
        image = ax.imshow(
            np.ma.masked_where(density.T == 0, np.log10(1 + density.T)),
            extent=(-bound, bound, -bound, bound), origin="lower",
            cmap=cmap, norm=scale, interpolation="nearest", aspect="equal",
        )
        ax.set_title(f"k = {k}, P = 30", fontsize=12)
        ax.set_xlabel(f"{rows:,} rows counted", fontsize=9)
    fig.supxlabel("Coordinate 1")
    fig.supylabel("Coordinate 2")
    fig.colorbar(image, ax=axes, shrink=0.82, label="log₁₀(1 + rows per bin)")
    fig.savefig(out, dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--figure", choices=("1", "S3", "both"), default="both")
    args = parser.parse_args()
    output = args.directory
    output.mkdir(parents=True, exist_ok=True)
    if args.figure in ("1", "both"):
        with plt.rc_context():
            billion(output / "deep1b-billion.pdf")
    if args.figure in ("S3", "both"):
        with plt.rc_context():
            imagenet(output / "imagenet-tsne-affinities.png")
