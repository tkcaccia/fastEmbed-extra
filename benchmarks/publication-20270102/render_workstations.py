"""Recreate the January workstation plots from summary measurements."""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys

from verify import ROOT, check, summary

sys.path.insert(0, str(ROOT.parent / "workstation-deep1b-embedding-scaling-20261214" / "report"))
import plot_style as style


SIZES = (1, 2, 5, 10, 20, 50)
SITES = {"linux": "cuda", "mac": "metal"}
ROUTES = ("resident", "file_backed")
PANEL_TITLES = {"linux": "Linux (Chiamaka)", "mac": "Mac"}
CAP = {("linux", "host_gib"): 16, ("mac", "mac_footprint_gib"): 28, ("linux", "cuda_gib"): 12}
CAP_COLOR, CAP_STYLE = "#be2b2b", (0, (4, 2))
MEASURED = {"measured", "single_planned"}
CAPACITY = {"native_ram_limit"}


def plot_axis(ax, scope, metric, baseline, sizes):
    baseline["axis_style"](ax, sizes)
    ax.set_xlim(0.83, 1.2 * max(sizes))
    offset_endpoint = metric != "cuda_gib" and 50 in sizes

    def point_x(size, backend):
        if size == 50 and offset_endpoint:
            return size * (0.935 if backend == "cpu" else 1.065)
        return size

    has_measurement = False
    for backend, (color, _) in baseline["BACKEND"].items():
        for route, (marker, style, _) in baseline["STORAGE"].items():
            found = {r["rows"] // 1_000_000: r for r in scope
                     if r["backend"] == backend and r["storage"] == route
                     and r["status"] in MEASURED and metric in r and r[metric] > 0}
            if not found:
                continue
            has_measurement = True
            observed_sizes = [size for size in sizes if size in found]
            x = [point_x(size, backend) for size in observed_sizes]
            values = [found[size][metric] for size in observed_sizes]
            ax.plot(x, values, color=color, ls=style, lw=1.25)
            for size, point in found.items():
                value = point[metric]
                if point["status"] in {"single_long", "single_planned"}:
                    ax.plot(point_x(size, backend), value, color=color, marker=marker,
                            ls="none", ms=5, zorder=3)
                else:
                    ax.errorbar(size, value,
                                yerr=[[max(0, value - point[f"{metric}_min"])],
                                      [max(0, point[f"{metric}_max"] - value)]],
                                color=color, fmt=marker,
                                ms=5, elinewidth=0.8, capsize=2, zorder=3)
    if metric == "time_s":
        for cell in scope:
            if cell["status"] in CAPACITY:
                level = .04 + .035 * (ROUTES.index(cell["storage"]) + 2 * (cell["backend"] != "cpu"))
                color = baseline["BACKEND"][cell["backend"]][0]
                size = cell["rows"] / 1_000_000
                marker, = ax.plot(point_x(size, cell["backend"]), level,
                                  marker="x", color=color, ms=5.5,
                                  ls="none", transform=ax.get_xaxis_transform(), clip_on=False)
                marker.set_gid(f"{cell['status']}-{cell['backend']}-{cell['storage']}-{cell['rows']}")
    if not has_measurement:
        ax.text(0.5, 0.49, "No verified fits yet", transform=ax.transAxes,
                color="#525861", ha="center", va="center", fontsize=8)


def set_log_limits(axis, *series, reference_values=()):
    intervals = [(cell.get(f"{metric}_min", cell[metric]), cell.get(f"{metric}_max", cell[metric]))
                 for cases, metric in series for cell in cases
                 if cell["status"] in MEASURED and metric in cell and cell[metric] > 0]
    intervals.extend((value, value) for value in reference_values)
    if not intervals:
        return
    low = min(bounds[0] for bounds in intervals)
    high = max(bounds[1] for bounds in intervals)
    padding = max(1.17, (high / low) ** .12)
    axis.set_ylim(low / padding, high * padding)


def tsne_panel(cases, baseline, sizes=SIZES):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator

    name = "t-SNE"
    fig = plt.figure(figsize=(7.5, 6.7))
    grid = fig.add_gridspec(3, 2, left=.14, right=.98, top=.84, bottom=.19,
                           hspace=.53, wspace=.43)
    by_site = {site: [row for row in cases if row["site"] == site] for site in SITES}
    time = fig.add_subplot(grid[0, 0])
    ram = fig.add_subplot(grid[1, 0], sharex=time)
    panels = [
        (time, "linux", "time_s", "Fit time (s)"),
        (fig.add_subplot(grid[0, 1], sharex=time, sharey=time), "mac", "time_s", ""),
        (ram, "linux", "host_gib", "Peak host RAM (GiB)"),
        (fig.add_subplot(grid[1, 1], sharex=time, sharey=ram), "mac", "mac_footprint_gib", "Peak shared RAM (GiB)"),
        (fig.add_subplot(grid[2, 0], sharex=time), "linux", "cuda_gib", "Peak CUDA VRAM (GiB)"),
    ]
    for index, (axis, site, metric, label) in enumerate(panels):
        if index < 2:
            axis.set_title(PANEL_TITLES[site], fontweight="semibold", pad=7)
        if label:
            axis.set_ylabel(label)
        plot_axis(axis, by_site[site], metric, baseline, sizes)
        cap = CAP.get((site, metric))
        if cap is not None:
            axis.axhline(cap, color=CAP_COLOR, linestyle=CAP_STYLE, linewidth=1.15,
                         zorder=2.1, gid="file-backed-memory-cap")
            axis.annotate(f"{cap:g} GiB", (.02, cap), xycoords=axis.get_yaxis_transform(),
                          xytext=(0, 2.5), textcoords="offset points", color=CAP_COLOR,
                          fontsize=7.2, va="bottom", zorder=4)
    peak_vram = panels[-1][0]
    set_log_limits(time, (cases, "time_s"))
    set_log_limits(ram, (by_site["linux"], "host_gib"), (by_site["mac"], "mac_footprint_gib"),
                   reference_values=(CAP["linux", "host_gib"],
                                     CAP["mac", "mac_footprint_gib"]))
    set_log_limits(peak_vram, (by_site["linux"], "cuda_gib"),
                   reference_values=(CAP["linux", "cuda_gib"],))
    for axis in (time, ram, peak_vram):
        low, high = axis.get_ylim()
        if high / low < 50:
            axis.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5), numticks=8))
    handles = [Line2D([], [], color=color, label="CPU (8 cores)" if backend == "cpu" else label, lw=2)
               for backend, (color, label) in baseline["BACKEND"].items()]
    handles += [Line2D([], [], color="#40454b", marker=marker, linestyle=style, label=label)
                for marker, style, label in baseline["STORAGE"].values()]
    handles.append(Line2D([], [], color=CAP_COLOR, linestyle=CAP_STYLE, label="File-backed cap"))
    statuses = Counter(cell["status"] for cell in cases)
    known = sum(statuses[state] for state in CAPACITY)
    if known:
        label = "RAM admission limit" if statuses["native_ram_limit"] == known else "Capacity limit"
        handles.append(Line2D([], [], color="#40454b", marker="x", linestyle="none", label=label))
    title = f"Deep1B {name} scaling"
    fig.suptitle(title, y=.975, fontsize=12, fontweight="semibold")
    fig.legend(handles=handles, loc="upper center", frameon=False, ncol=4,
               bbox_to_anchor=(.51, .935), fontsize=8, columnspacing=1.4)
    fig.supxlabel("Deep1B input rows (millions)", y=.117, fontsize=9)
    completed = sum(statuses[state] for state in MEASURED)
    remaining = len(cases) - completed - known
    caption = f"{completed}/{len(cases)} measured cells · {known} capacity-limited"
    if remaining:
        caption += f" · {remaining} without a verified summary"
    if 50 in sizes:
        caption += " · one fit per measured 50M configuration"
    fig.text(.5, .078, caption, ha="center", fontsize=7.3, color="#525861")
    measure_note = "Both systems use the same saved rank-30 KNN. Fit times exclude neighbor search."
    if known and 50 not in sizes:
        fig.text(.5, .025, "A cross marks a capacity limit without a measured fit time.",
                 ha="center", fontsize=7.3, color="#525861")
    if 50 in sizes:
        extension = "50M: shared Ada HNSW neighbors, with points offset for visibility."
        fig.text(.5, .025, extension, ha="center", fontsize=7.3, color="#525861")
    fig.text(.5, .050, measure_note,
             ha="center", color="#525861", fontsize=7.3)
    return fig


def umap_panel(cells, out):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator
    plt = style.plt
    fig = plt.figure(figsize=(7.5, 6.7))
    grid = fig.add_gridspec(3, 2, left=.14, right=.98, top=.835, bottom=.17, hspace=.53, wspace=.43)
    time = fig.add_subplot(grid[0, 0])
    ram = fig.add_subplot(grid[1, 0], sharex=time)
    vram = fig.add_subplot(grid[2, 0], sharex=time)
    panels = [(time, 'linux', 'time_s', 'Fit time (s)'),
              (fig.add_subplot(grid[0, 1], sharex=time, sharey=time), 'mac', 'time_s', ''),
              (ram, 'linux', 'host_gib', 'Peak host RAM (GiB)'),
              (fig.add_subplot(grid[1, 1], sharex=time, sharey=ram), 'mac', 'mac_footprint_gib', 'Peak shared RAM (GiB)'),
              (vram, 'linux', 'cuda_gib', 'Peak CUDA VRAM (GiB)')]
    limits = defaultdict(list)
    for ax, site, metric, label in panels:
        style.axis_style(ax, SIZES)
        ax.set_xlim(.83, 1.2 * max(SIZES))
        ax.set_ylabel(label)
        if metric == 'time_s':
            ax.set_title('Linux (Chiamaka)' if site == 'linux' else 'Mac', fontweight='semibold', pad=7)
        shared = {'time_s': time, 'host_gib': ram, 'mac_footprint_gib': ram, 'cuda_gib': vram}[metric]
        for backend in (('cuda',) if metric == 'cuda_gib' else ('cpu', SITES[site])):
            color = style.BACKEND[backend][0]
            for route, (marker, line, _) in style.STORAGE.items():
                series = [r for r in cells if (r['site'], r['backend'], r['route']) == (site, backend, route)]
                check(tuple(r['millions'] for r in series) == SIZES, 'Size order changed')
                # A sole run has a normal marker and remains part of the line.
                # An admission refusal breaks the line and has no numerical value.
                points = [r[metric]['median'] if metric in r else math.nan for r in series]
                ax.plot(SIZES, points, color=color, linestyle=line, lw=1.25,
                        marker=marker, ms=5, zorder=3, gid=f'{site}-{metric}-{backend}-{route}')
                for r in series:
                    x = r['millions']
                    if r['status'] == 'memory_refusal':
                        if metric == 'time_s':
                            ax.plot(x, .055 if backend == 'cpu' else .12, marker='x', color=color, ms=5.5,
                                    ls='none', transform=ax.get_xaxis_transform(), clip_on=False)
                        continue
                    s = r[metric]
                    limits[shared] += [s['minimum'], s['maximum']]
                    if r['fits'] > 1:
                        ax.errorbar(x, s['median'], yerr=[[s['median']-s['minimum']], [s['maximum']-s['median']]],
                                    fmt='none', color=color, elinewidth=.8, capsize=2, zorder=2.8)
        cap = CAP.get((site, metric))
        if cap is not None:
            limits[shared].append(cap)
            ax.axhline(cap, color=CAP_COLOR, linestyle=CAP_STYLE, linewidth=1.15, zorder=2.1,
                       gid=f'{site}-{metric}-file-backed-cap')
            ax.annotate(f'{cap} GiB', (.02, cap), xycoords=ax.get_yaxis_transform(), xytext=(0, 2.5),
                        textcoords='offset points', color=CAP_COLOR, fontsize=7.2, va='bottom', zorder=4)
    for ax in (time, ram, vram):
        lo, hi = min(limits[ax]), max(limits[ax])
        pad = max(1.25, (hi / lo)**.12)
        ax.set_ylim(lo / pad, hi * pad)
        if hi * pad**2 / lo < 50:
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5), numticks=8))
    refusals = sum(row['status'] == 'memory_refusal' for row in cells)
    handles = [Line2D([], [], color=c, label='CPU (8 cores)' if k == 'cpu' else v, lw=2)
               for k, (c, v) in style.BACKEND.items()]
    handles.extend(Line2D([], [], color='#40454b', marker=m, linestyle=s, label=v)
                   for m, s, v in style.STORAGE.values())
    handles.append(Line2D([], [], color=CAP_COLOR, linestyle=CAP_STYLE, label='File-backed cap only'))
    if refusals:
        handles.append(Line2D([], [], color='#40454b', marker='x', ls='none', label='Resident memory limit'))
    fig.suptitle('Deep1B fuzzy UMAP scaling', y=.975, fontsize=12, fontweight='semibold')
    fig.legend(handles=handles, loc='upper center', frameon=False, ncol=4,
               bbox_to_anchor=(.51, .935), fontsize=8, columnspacing=1.4)
    fig.supxlabel('Deep1B input rows (millions)', y=.095, fontsize=9)
    notes = ['Both systems use the same saved rank-30 KNN. Fit times exclude neighbor search.',
             'Points show medians and bars show ranges. A single fit was used at 50M and for first fits over one hour.']
    if refusals:
        notes.append('Crosses indicate resident memory refusals. No fit time was recorded for these cases.')
    for pos, note in enumerate(notes):
        fig.text(.5, .065-.026*pos, note, ha='center', fontsize=7.2, color='#525861')
    check(len(fig.axes) == 5, 'Unexpected panel count')
    target = out / 'deep1b-umap-scale.pdf'
    fig.savefig(target, metadata={'Title': 'Deep1B fuzzy UMAP scaling', 'Creator': 'fastEmbedR replication',
                                  'CreationDate': None})
    plt.close(fig)


def render(output):
    rows = summary("workstations", 96, "site", "method", "rows", "backend", "storage")
    tsne, umap = [], []
    for row in rows:
        site = row["site"]
        n = int(row["rows"])
        data = dict(site=site, backend=row["backend"], status=row["status"])
        memory = "host_gib" if site == "linux" else "mac_footprint_gib"
        measures = [("time_s", "time_s"), ("ram_gib", memory), ("cuda_gib", "cuda_gib")]
        if row["method"] == "tsne":
            data.update(rows=n, storage=row["storage"])
            for key, name in measures:
                if row[key]:
                    for suffix in ("", "_min", "_max"):
                        data[name + suffix] = float(row[key + suffix])
            tsne.append(data)
        else:
            data.update(millions=n // 10**6, route=row["storage"], fits=int(row["fits"]))
            for key, name in measures:
                if row[key]:
                    data[name] = dict(median=float(row[key]), minimum=float(row[key + "_min"]),
                                      maximum=float(row[key + "_max"]))
            umap.append(data)
    output.mkdir(parents=True, exist_ok=True)
    tsne.sort(key=lambda cell: cell["rows"])
    fig = tsne_panel(tsne, vars(style))
    fig.savefig(output / "deep1b-tsne-scale.pdf",
                metadata={"Title": "Deep1B tsne workstation scaling",
                          "Creator": "fastEmbedR replication", "CreationDate": None})
    style.plt.close(fig)
    umap_panel(umap, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)
