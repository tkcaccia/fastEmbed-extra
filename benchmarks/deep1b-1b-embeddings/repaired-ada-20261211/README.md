# Article Figure 1 · Deep1B, one billion rows

This figure shows the repaired-graph 2D t-SNE and fuzzy UMAP fits in §6.1.
Each layout contains one billion finite coordinate pairs. Each panel counts
all rows on its own full-extent 1,024 × 1,024 grid. A shared logarithmic
colour scale gives the number of rows per bin. The renderer reads compact
integer counts. Full coordinate files and source vectors remain on site.

| Panel | Fit job | Base fastEmbedR | Schedule |
| --- | --- | --- | --- |
| t-SNE | 1752663 | `7e5187e` with the recorded repair overlay | 750 iterations from saved PCA scores |
| UMAP | 1753430 | `f642d6c` with the recorded repair overlay | 200 epochs from a separately fitted spectral initialization |

Both processed 1,000,000,000 Deep1B base vectors with 96 input features on
40 CPU cores using resident rank-30 neighbours. [Fit receipts](fit-receipts.json)
bind the graph, runtime, complete coordinates, and common 2,048-row
evaluation panel. The source locks include full package revisions. The
[original-graph measurements](../original-graph-baselines/README.md) and
the new [file-backed CUDA t-SNE fit](../cloud-rtx-tsne-20261214/README.md)
are indexed under article Table 2. Each fit used its recorded graph,
software and hardware configuration.

## Replay the published panels

Use Python with NumPy and Matplotlib. From this directory:

```sh
sha256sum --check SHA256SUMS
python3 render-panels.py /tmp/fastembedr-figure-1
```

The replay verifies both histogram digests and checks that each grid counts
exactly one billion rows. It writes `figure-1-deep1b-layouts.pdf`, a PNG,
and an audit JSON. The fit and quality computations are already recorded
in the linked receipts. This replay regenerates the figure from counts.
