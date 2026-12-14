# flow18 reference run

The Section 4 output was generated on Ubuntu 22.04.5 with R 4.6.0,
float 0.3-3, and the [pinned package sources](../README.md#run-the-example).
The annotated FCS and class dictionary matched the Figshare checksums. The runner verified 8,000
finite coordinate pairs for each method.

| Setting | t-SNE | Fuzzy UMAP |
|---|---|---|
| Optimizer backend | CPU | CPU |
| Effective workers | 1 | 1 |
| Dimensions | 2 | 2 |
| Neighborhood | 30 Euclidean neighbors | 30 Euclidean neighbors |
| Initialization | Randomized PCA | Spectral |
| Schedule | 250 early-exaggeration + 500 ordinary iterations | 500 epochs |
| Seed | 42 | 42 |

The source calls produce the [summary CSV](fit-summary.csv), the
[console output](example-output.txt) printed in the article, and the
paired figure. The [class key](class-key.csv) records the label counts for
the plotted rows. The measures compare exact within-panel ranks at 30
neighbors for a common evaluation panel of 1,000 fitted rows.
