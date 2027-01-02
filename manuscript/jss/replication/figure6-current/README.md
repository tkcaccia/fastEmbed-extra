# Figure 6. GPU scaling on 50 million Deep1B vectors

The [figure](../../figures/resident-gpu-scale.pdf) uses one, two, four and
eight RTX PRO 6000 Blackwell GPUs. The [data](figure6.csv) preserve the
observations audited on 1 January 2027. Each row of panels shares a
logarithmic scale. The file name retains the article's original LaTeX link.

## Reproduce the figure offline

Use R with Cairo graphics and Liberation Sans. From this directory run

```sh
sha256sum --check --strict SHA256SUMS
Rscript --vanilla verify.R .
Rscript --vanilla render.R figure6.csv reproduced.pdf
```

The checks cover 28 points on the scaling curves, four supplied-start
observations, two failed calls and six configurations without a matching
fit. They also compare per-device memory, quality scores and source
identifiers with the related tables. [The caption](caption.tex) uses the
article's existing figure label. These steps require no GPUs or raw data.

## What each clock measures

- **KNN.** The fastEmbedR workflow uses faissR. The timed call includes
  index construction, search and graph return or file output. The resident
  planner selected different index settings for one and multiple GPUs.
  All measured KNN configurations exceeded 0.99 recall on 128 exact
  queries and on a held-out subset of 64. Separate instructions cover
  [resident KNN](../../../../benchmarks/deep1b50m-cuda-scaling/resident-current/knn-scaling.md)
  and the [file-backed KNN protocol](../../../../benchmarks/deep1b50m-cuda-scaling/file-backed-knn/README.md).
- **t-SNE.** The fastEmbedR times include neighbor repair, CUDA PCA,
  affinity preparation and 750 iterations at perplexity 30.
- **Fuzzy UMAP.** The fastEmbedR times include building the fuzzy graph,
  computing spectral coordinates and running 200 epochs. Resident UMAP
  repaired 17,309 rows, used 25 spectral steps and set minimum distance to
  0.01. File-backed UMAP received no corrections, ran 50 spectral steps on
  the first GPU and set minimum distance to 0.1. Compare GPU counts within
  each curve. The difference between curves also reflects these settings.

The rerun guides cover [resident t-SNE](../../../../benchmarks/deep1b50m-cuda-scaling/resident-current/tsne-scaling.md),
[resident UMAP](../../../../benchmarks/deep1b50m-cuda-scaling/resident-current/umap-scaling.md)
and [file-backed t-SNE and UMAP](../../../../benchmarks/deep1b50m-cuda-scaling/file-backed-embeddings/README.md).

Both fastEmbedR embeddings start from the same saved rank-30 graph.
Their timers exclude neighbor search and offline graph import. The timed
KNN calls used separate graphs. Adding the three columns would combine
independent workflows. Resident t-SNE on four and eight GPUs reports the
median time and largest peaks of two trials on a shared host. Other points
represent single observations. The small differences between four and
eight GPUs do not establish a repeatable speed advantage.

## RAPIDS comparisons

cuVS provides the KNN curve. The four successful
[cuML UMAP fits](rapids-umap.csv) each used **one fitting GPU**. From
left to right, the four open circles at one GPU distinguish graphs built
on one, two, four and eight cards. These times include loading the graph
and starting coordinates but exclude computing those coordinates.
[The two failed calls](failed-attempts.csv) have labels only. cuML t-SNE
exhausted device memory. cuML UMAP with a spectral start returned at least
one nonfinite coordinate. The first failing stage and total number of
affected rows are unknown.

The [integrated eight-GPU RAPIDS workflow](../../../../benchmarks/deep1b50m-cuda-scaling/rapids-integrated-8gpu/RESULTS.md)
includes KNN and uses a supplied start. It took 1,382.39 s, compared with
1,424.59 s for separate calls combining eight-GPU search with one-GPU
UMAP. The difference was 42.20 s (2.96%). The separate timings exclude
graph export. The integrated result appears only in the article text.

## Memory and quality

File-backed runs allowed 12.8 GiB process RAM, 4.625 GiB working VRAM
per GPU and a separate 1.5 GiB context allowance per GPU. Cached reads
limit what these runs tell us about SSD throughput or billion-row
performance. Scratch excludes staged inputs. Total VRAM is the largest
simultaneous sum. Peak VRAM per GPU is the highest
[individual reading](file-backed-devices.csv). The fastEmbedR RAM
measurements cover the fitting process. Resident t-SNE excludes a
separately held 31.2 GB input image. RAPIDS sampled the worker process
group over its lifetime.

[Neighborhood scores](file-backed-quality.csv) use a fixed 2,000-row
panel. Columns ending in `_at_30` refer to ranks within that panel.
The separate `exact128_links` and `saved_graph_links_2000` counts evaluate
128 and 2,000 queries against all 50 million positions. Their reference
neighbors come from exact search and the supplied graph before repair,
respectively. The [file-backed scoring command](../../../../benchmarks/deep1b50m-cuda-scaling/file-backed-embeddings/README.md#measure-one-fit)
recomputes both counts outside the fit timer.
The integrated cuML UMAP scored higher on trustworthiness and neighbor
preservation than either fastEmbedR configuration. Different graphs and
starts prevent attribution to the optimizer. A [boundary audit](umap-corner-audit.json)
found that two disconnected groups of 16 and 31 rows shared the same
resident UMAP coordinates. The evaluation sample missed those groups.

## What can be reconstructed

[Source identifiers](source-locks.csv) associate each fastEmbedR result
with the tested trees of both packages through `source_sha256`.
The [file-backed build record](file-backed-source.json) includes archive
hashes. An `exact_public_commit` has the same Git tree as the tested
source. Five of eight package trees have such a match. Both packages
in the resident UMAP study and fastEmbedR in the file-backed study
used development trees without an exact match in public main history at
the audit. The base commit alone cannot reproduce those trees. The
historical patches, raw data and full coordinates are outside this
figure replay. The [resident runbook](../../../../benchmarks/deep1b50m-cuda-scaling/resident-current/README.md)
documents the related protocols.
