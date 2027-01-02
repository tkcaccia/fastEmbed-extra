# Replication and evidence

Use the [benchmark index](../../../benchmarks/publication-benchmarks.csv)
for the code and evidence behind each numbered display. The
[publication index](publication-index.csv) records stable LaTeX labels.
The [replay guide](replay-map.md) gives the commands for the retained results.

## Small CPU reproduction on generated data

From the repository root, run the following in a shell on a Linux
workstation with R 4.6 and the packages below installed. No GPU,
input downloads or access to a cluster are needed for the example.

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 TZ=UTC
ctl=benchmarks/linux/jss-memory-aware-20261124
Rscript --vanilla "$ctl/reproduce-cpu.R" "$ctl/fit-precomputed.R"
```

We ran this command with [faissR 0.1.3](https://github.com/tkcaccia/faissR/commit/897223468e82aa562c52322a65bc9dedecddaa9e)
and [fastEmbedR 0.2.0](https://github.com/tkcaccia/fastEmbedR/commit/67c2c84628cbeaf83021a5d3680de152e760fb6a)
on Linux. The [installation guide](https://github.com/tkcaccia/fastEmbedR/blob/main/docs/installation.md)
lists build requirements. To select these revisions in a fresh R
library, use the following R commands.

```r
install.packages("remotes")
Sys.setenv(FAISSR_FAISS_SOURCE = "bundled", FAISSR_USE_CUDA = "0",
           FASTEMBEDR_USE_CUDA = "0")
remotes::install_github("tkcaccia/fastEmbedR",
    ref = "67c2c84628cbeaf83021a5d3680de152e760fb6a", upgrade = "never")
```

This version of fastEmbedR pins the faissR revision above. The
[example](../../../benchmarks/linux/jss-memory-aware-20261124/reproduce-cpu.R)
generates 192 observations with eight features. It checks rank-two
PCA, compares both KNN results with an exact search and verifies all
neighbor IDs and distances after writing the shared graph to disk.
The two recall values should both be 1. The script checks Leiden and
Louvain on a shared graph and verifies finite coordinates for every
row from both storage routes. The [embedding calls](../../../benchmarks/linux/jss-memory-aware-20261124/fit-precomputed.R)
must each report zero neighbor search time. The short t-SNE test
uses 30 neighbors, perplexity 10 and 20 + 40 iterations. Its times
do not enter any article comparison.

## Archived evidence

The [November console output](../../../provenance/runs/20261126-jss-current-clean-cpu-a1/stdout.txt)
records a different build. Its helper checksum and site-specific
installation instructions apply to the original job. Use the command
above for this checkout. The [source pages](supplement-evidence/source-page-lineage.md)
identify the preserved historical displays.
