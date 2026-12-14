# Section 4 worked example with flow18

This example downloads the processed flow18 marker table used by
[Belkina et al.](https://doi.org/10.1038/s41467-019-13055-y) from their
[opt-SNE dataset release](https://doi.org/10.6084/m9.figshare.9927986.v1).
It fits t-SNE and fuzzy UMAP on 8,000 evenly spaced rows chosen from the
1,000,021 published events. It uses all 11 transformed marker columns
with single-precision storage. The figures color each point by its
transformed CD4 intensity on the same scale in both panels.

## Run the example

Install `float` and the package revisions below. The
[fastEmbedR installation guide](https://github.com/tkcaccia/fastEmbedR#installation)
covers native build prerequisites. A CPU installation is sufficient.

| Package | Source revision |
|---|---|
| gpuinfo | [`a1122acf`](https://github.com/tkcaccia/gpuinfo/tree/a1122acf1cdf59c2fb2e19283353f3231d85bde3) |
| faissR | [`2952e37`](https://github.com/tkcaccia/faissR/tree/2952e37af1003c66161347ef44d47ca186b30502) |
| fastEmbedR | [`89a71f6`](https://github.com/tkcaccia/fastEmbedR/tree/89a71f66d97606fc51765e4e8da7cf7b7aac9495) |

Run from the repository root with a new output directory.

```sh
Rscript --vanilla benchmarks/worked-example-flow18/code.R /path/to/flow18-output
```

The optional second path is a download cache. Without it, the CSV is
downloaded to R's temporary directory. Allow about 100 MB for the input.
The example uses one CPU worker and needs no account or token.

[`download-data.R`](download-data.R) exposes
`download_optsne_data(dataset, directory)`. It accepts `"flow18"` and
`"mass41"` and verifies the source bytes before returning the local CSV
path. Neither dataset is distributed in the package or repository.

| Source CSV | Size, bytes | Source MD5 |
|---|---:|---|
| [flow18](https://ndownloader.figshare.com/files/17865890) | 100,182,061 | `6d8e90a70b813d9ba2b5e86de3572b27` |
| [mass41](https://ndownloader.figshare.com/files/17865896) | 125,049,619 | `d05f21f5b49f9fab17a61ead37042f50` |

## Output

[`fit-example.R`](fit-example.R) contains the calls printed in the paper.
Both embeddings reuse one rank-30 search and each applies its own neighbor
repair. The t-SNE fit runs 750 iterations in two phases and fuzzy UMAP runs
500 epochs under the default policy for this input size. The runner checks
both coordinate matrices and writes the following files.

- `flow18-embeddings.pdf` and `flow18-embeddings.png` show all 8,000
  fitted events.
- `fit-summary.csv` and `example-output.txt` give dimensions, the actual
  backend and two neighborhood measures. Trustworthiness and preservation
  use exact ranks on the same 1,000-row evaluation panel, with seed 42 and
  *k* = 30. See the [reference run](reference/fit-summary.csv).
- `session-info.txt` records the dataset checksum, resolved fit settings
  and R session information. See the [reference run](reference/run.md) for
  the package schedule and workers used in the manuscript.

A fixed seed and one CPU worker make repeated fits comparable.
The coordinates and scores can vary across builds.
