# Benchmarks

> Historical document from the [package archive](README.md). Statements
> about package versions, software interfaces and results refer to that time.

## Publication Quality Outputs

The publication benchmark scripts report total elapsed runtime and embedding
quality in the same row. Runtime alone is not used to support the main
performance claim. Each successful benchmark row includes:

- runtime in seconds;
- peak RSS memory when `/usr/bin/time -v` is available;
- trustworthiness;
- nearest-neighbor preservation at k = 15, 30, and 50;
- silhouette score when labels are available;
- embedding-space KNN label accuracy when labels are available.

The HPC driver writes the manuscript-facing files:

- `embedding_quality_table.csv`;
- `embedding_quality_table.md`;
- `embedding_parameter_table.csv`;
- `embedding_parameter_table.md`;
- `embedding_runtime_quality_pareto.csv`;
- `embedding_runtime_quality_pareto.png`;
- `benchmark_command_lines.txt`;
- `sessionInfo.txt`;
- `reproducibility_manifest.txt`;
- `reproducibility_manifest.json` when `jsonlite` is installed.

The table and Pareto plot are generated for all completed rows and prioritize
the reviewer-requested datasets plus the explicit metabolomics benchmark:
`MNIST`, `FashionMNIST`, `flow18`, `mass41`, `imagenet`,
`FlowRepository_FR-FCM-ZYRM_files`, and `MetRef`. These outputs are intended to
support the Results section claim that speed improvements do not come from a
material loss of embedding quality.

`MetRef` is the metabolomics dataset in the publication embedding benchmark.
Simulated matrices are reserved for nearest-neighbor stress testing and are
not used as evidence for UMAP/t-SNE embedding quality in the manuscript.

The parameter table records the settings needed to interpret benchmark
fairness: `n_neighbors`/`k`, perplexity, iterations or epochs, early
exaggeration, learning-rate policy, initialization, distance metric, thread
count, random seed, approximate versus exact or package-internal KNN, and
whether KNN was precomputed or computed internally. Complete-call
comparisons require the same input-to-output boundary. Direct-Python fit
times and complete R-call times are reported separately; their ratio is
not a speedup estimate. Search accuracy, affinity support, output scope,
and embedding quality must be shown beside timing.

See the [historical recording protocol](reproducibility.md).

## Reference Implementation Validation

The original reference check used iris, exact Euclidean neighbors and a
fixed PCA initialization for t-SNE. These observations belong to that run.
The original program is outside the current replication suite.

The validation compares:

- `fastEmbedR::tsne_knn()` against `Rtsne::Rtsne_neighbors()` using the
  same exact KNN matrix and fixed PCA initialization. Because iris is a small
  correctness check, the fastEmbedR run uses the exact negative-gradient path
  rather than the large-data FFT-grid approximation;
- `fastEmbedR::umap_knn(..., graph_mode = "fuzzy")` against `uwot::umap()`;
- the fastEmbedR UMAP sparse graph from `prepare_umap_knn()` against
  `uwot::similarity_graph()`.

The reported checks include trustworthiness, nearest-neighbor preservation,
embedding-space KNN label accuracy, t-SNE KL/cost traces where available,
Procrustes-aligned embedding similarity, UMAP graph edge overlap, and UMAP
common-edge weight correlation. The goal is not bitwise identity. Parallel
floating-point reductions, stochastic edge sampling, and implementation-level
optimizer differences are expected to change the exact coordinates. The
validation asks whether the native implementation preserves the same local
structure, reaches a comparable t-SNE objective value, and builds a UMAP graph
consistent with the reference implementation.

For the current iris validation run, fastEmbedR interpolation-based t-SNE and
`Rtsne_neighbors()` reached nearly identical final KL values (`0.30910` versus
`0.30887`), the same embedding-space KNN label accuracy (`0.967`), and a
Procrustes-aligned coordinate correlation of `0.848` under the fixed PCA
initialization. The fastEmbedR fuzzy UMAP graph had high common-edge weight
agreement with `uwot::similarity_graph()` (Spearman correlation `0.970` on
common edges).
