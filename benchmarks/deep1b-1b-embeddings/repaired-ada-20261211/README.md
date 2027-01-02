# Historical Ada CPU layouts for one billion Deep1B rows

An earlier edition used these resident CPU fits in Figure 1.
The [January Figure 1 and Table 2](../../publication-20270102/README.md)
use the two file-backed CUDA fits. The filenames here retain the
earlier figure number.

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
[original-graph measurements](../original-graph-baselines/README.md)
describe separate runs before neighbor repair.

## Replay the Ada panels

Use Python with NumPy and Matplotlib. From this directory:

```sh
sha256sum --check SHA256SUMS
python3 render-panels.py /tmp/fastembedr-figure-1
```

The replay verifies both histogram digests and checks that each grid counts
exactly one billion rows. It writes `figure-1-deep1b-layouts.pdf`, a PNG,
and an audit JSON. The fit and quality computations are already recorded
in the linked receipts. This replay regenerates the figure from counts.
