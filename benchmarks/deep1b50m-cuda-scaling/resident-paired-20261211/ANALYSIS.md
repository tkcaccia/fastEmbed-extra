# Resident scaling on Deep1B 50M

Figure 6 compares resident workflows on 1, 2, 4 and 8 RTX PRO 6000 GPUs
using 50 million 96-feature float32 vectors. Each point represents one
eligible fit. The dated measurement table preserves the original worker
and provider outcomes. [Measurement table](figure4-resident-rtx.csv)
· [Provider and worker receipts](verified-receipts/collection.json)

## Timing boundaries

KNN search and rank-two PCA have separate clocks. fastEmbedR t-SNE uses
supplied seed-42 random coordinates and rank-30 neighbours. Its clock includes
graph validation, neighbour repair, materialisation, loading the supplied
start, and the t-SNE fit. The cuML comparator uses FFT t-SNE and an internal
random start. On one RTX PRO 6000 it reached the full-data worker and failed
while requesting an additional 12.4 GB of device memory. That attempt
establishes a capacity outcome. The figure has no completed t-SNE timing
or layout quality score for cuML.

Both fuzzy UMAP workflows use the same supplied two-dimensional starting
coordinates and 200 epochs. The clock includes loading those coordinates,
preparing the fuzzy graph, and optimisation. The common start was generated
before timing. This setup excludes spectral initialisation. fastEmbedR
also times its neighbour validation and repair. cuML times the precomputed
KNN graph import and the public fit, which builds the fuzzy graph. Each
workflow supplies its own audited KNN graph. KNN search, coordinate export
and the independent quality audit are outside the embedding clocks. Host RAM
and VRAM are sampled over each worker's lifetime. Total VRAM is the peak
simultaneous sum, and card VRAM is the largest individual peak.

## Scaling and resource use

- **KNN.** faissR uses cuVS-backed CAGRA with an NN-descent index builder.
  The comparator is the RAPIDS cuVS all-neighbours graph builder configured
  with local NN-descent and overlapping partitions. Observed KNN times were
  574.6, 503.7, 481.8 and 510.0 s for faissR, and 1480.1, 1277.3, 1187.6 and
  1161.4 s for cuVS. The faissR workflow was 2.28–2.58 times as fast across
  the paired allocations. Increasing faissR from four to eight devices
  reduced index construction by 6.0 s and increased the search stage by
  35.5 s. Each device still processed all queries against its reference
  shard. Candidate merging also increased, largely overlapping search. The
  fastest observed faissR fit used four devices. The largest per-card
  VRAM peak fell from 12.53 to 6.59 GiB between four and eight. Held-out
  exact-reference recall@30 varied from 0.9969 to 1.0000 for faissR and from
  0.9938 to 0.9948 for cuVS, based on 64 fixed held-out queries.
- **PCA.** Rank-two covariance PCA in fastEmbedR fell from 13.5 s on
  two GPUs to 10.9 s on eight, a 1.24-fold speedup. cuML fell from
  59.7 s on one GPU to 28.9 s on eight, a 2.06-fold speedup.
  At eight GPUs, the synchronised cuML fit and transform itself took
  12.25 s, with 16.28 s for Dask setup and distribution and 0.39 s for
  collection. The displayed 2.64-fold comparison concerns the recorded
  workflows. At eight, peak host RAM was 23.27 GiB for fastEmbedR and
  36.09 GiB for cuML, and aggregate VRAM was 4.52 and 56.00 GiB,
  respectively. Both passed their score projection checks.
- **t-SNE.** fastEmbedR fell from 381.8 s on two GPUs to 208.9 s on
  eight, a 1.83-fold speedup. At eight GPUs, total device-memory use
  peaked at 37.08 GiB across the allocation and at 4.87 GiB on the
  largest card. The cuML capacity outcome provides no
  cross-implementation speed ratio.
- **UMAP.** The fastEmbedR fit took 384.7, 350.6, 275.8 and 247.0 s.
  The eight-card fit was 1.56 times as fast as the one-card fit. The timed
  optimiser stage improved 2.66-fold, from 91.4 to 34.3 s. About 86% of
  the eight-card fit was outside that stage, including 103.2 s of fuzzy
  graph construction. cuML consumed a graph from the allocation's cuVS
  KNN run and ran every UMAP layout on one GPU. Its observed fit times
  were 298.0, 259.3, 259.3 and 263.2 s. The cuML workflow finished first
  at the one-card allocation. The eight-card fastEmbedR fit finished
  16.1 s earlier than the corresponding cuML workflow. At eight,
  fastEmbedR's peak was 7.02 GiB per card and 56.05 GiB total, compared
  with 40.44 GiB for both measures on one. The retained cuML layout
  receipts verify finite coordinates. Numerical neighbourhood scores
  are unavailable for those cells.

Distributing the fastEmbedR layouts reduced wall time and the per-card
memory requirement, with sublinear scaling. The additional GPUs also
raised aggregate device-memory use. Graph preparation and other fixed costs
limited full-fit speedup. The KNN and PCA observations cover the
implementation, tuning, transfer and synchronisation costs in each timed
workflow. The measurements apply to this input, allocation class, and
software configuration.

API names and roles are documented in the
[RAPIDS cuVS all-neighbours API](https://docs.nvidia.com/cuvs/api-reference/python-api-neighbors-all-neighbors),
[cuML Dask API](https://docs.rapids.ai/api/cuml/nightly/api/cuml.dask/), and
[cuML manifold API](https://docs.rapids.ai/api/cuml/legacy/api/cuml.manifold/).
