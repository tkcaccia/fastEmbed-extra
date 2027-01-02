# Figure E1. Section 4 worked example with flow18

This example downloads the annotated flow18 file used by
[Belkina et al.](https://doi.org/10.1038/s41467-019-13055-y) and the class
dictionary from the [version 2 opt-SNE dataset release](https://doi.org/10.6084/m9.figshare.9927986.v2).
It fits t-SNE and fuzzy UMAP on 8,000 evenly spaced rows from the
1,000,021 published events. Both methods use the 11 transformed marker
columns of the opt-SNE marker table in single precision. Both plots use the
source authors' 16 named expert-gated classes. The labels are used only
for display.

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

The optional second path is a download cache. Without it, the files are
downloaded to R's temporary directory. Allow about 105 MB for the inputs.
The example uses one CPU worker and needs no account or token.

[`read-flow18.R`](read-flow18.R) checks the source files and reads the
marker values and class IDs from the same FCS records.

| Source file | Size, bytes | Source MD5 |
|---|---:|---|
| [Annotated flow18 FCS](https://ndownloader.figshare.com/files/17865887) | 104,005,051 | `ce53f2d3759ced37595b21c9130396a5` |
| [Class dictionary](https://ndownloader.figshare.com/files/22522529) | 336 | `4e4ae60b6bd89eb68c6eaef666c09c0e` |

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
  fitted events with the same class legend. The article uses the PDF
  as `figures/worked-example-flow18.pdf` for Figure E1.
- `class-key.csv` gives class IDs, names, counts, and plot colors.
- `fit-summary.csv` and `example-output.txt` give dimensions, the actual
  backend and two neighborhood measures. Trustworthiness and preservation
  use exact ranks on the same 1,000-row evaluation panel, with seed 42 and
  *k* = 30. See the [reference run](reference/fit-summary.csv).
- `session-info.txt` records the input checksums, resolved fit settings
  and R session information. See the [reference run](reference/run.md) for
  the package schedule and workers used in the manuscript.

A fixed seed and one CPU worker make repeated fits comparable.
The coordinates and scores can vary across builds.
