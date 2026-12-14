# Replication and evidence

Use the [benchmark index](../../../benchmarks/publication-benchmarks.csv)
for the code and evidence behind each numbered display. The
[publication index](publication-index.csv) records stable LaTeX labels.
The [replay guide](replay-map.md) gives the commands for the retained results.

## Small CPU reproduction on generated data

Start with the [pinned clean Linux CPU replay](../../../provenance/runs/20261126-jss-current-clean-cpu-a1/manifest.md)
for the exact build recipe, package pins, and captured `sessionInfo()`.
It checks the resident and file-backed routes with generated data and
supplied neighbors on a fresh CPU-only installation.

The [fastEmbedR 47915ac replay](../../../provenance/runs/20261126-jss-small-cpu-release-47915ac-a3/manifest.md)
includes the 192-row generated example and its captured `sessionInfo()`.
It checks CPU resident and file-backed KNN, PCA, t-SNE and UMAP,
plus Leiden and Louvain on the same graph. The replay uses at most
two CPU workers and gives the exact package revisions.

The [clean Linux CPU installation and replay](../../../provenance/runs/20261125-jss-small-cpu-reproduction-a1/manifest.md)
pins the three package commits and records the build, exit status and
`sessionInfo()`. It checks independently scored KNN and rank-two PCA,
t-SNE and UMAP with the same supplied neighbors in resident and file-backed
storage, and Leiden and Louvain on one prepared graph. The example
generates its 192-row input and uses at most two CPU workers.

The [resident iris reproduction](../../../provenance/runs/20261126-jss-resident-cpu-reproduction-a2/manifest.md)
checks the public calls on a newer pinned build with CUDA hidden.
The script explicitly runs a one-core Leiden fit so a pre-existing
`n.cores` option does not change its restart configuration.

## Archived evidence

Use the [benchmark index](../../../benchmarks/publication-benchmarks.csv) for the studies in this
edition and the [bundled source pages](supplement-evidence/source-page-lineage.md)
for exact supplementary replay. The historical gallery, KNN routing notes and
earlier table labels describe archived campaigns. They are separate from the
current replay inputs.
