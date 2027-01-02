# Resident Deep1B 50M with initialization included

This directory documents the earlier resident comparison. See
[Figure 6](../../../manuscript/jss/replication/figure6-current/README.md)
for the current resident and file-backed data and rendering instructions.

The [Figure 6 t-SNE worker](tsne-scaling.md) reads a saved graph,
times the embedding with native CUDA PCA and checks the recorded work
on each GPU. It uses a different source pair from the December 26 study.
[File-backed t-SNE and UMAP](../file-backed-embeddings/README.md)
use the same neighbor data.

The [29 December resident UMAP comparison](umap-scaling.md) reports one
to eight GPUs on the same saved graph. It includes fresh spectral
initialization and all 200 epochs. It documents which source build was
measured and which checks were repeated for the released packages.

The [28 December resident KNN comparison](knn-scaling.md) covers one, two,
four and eight GPUs with the updated faissR selector. Its runner and timings
are separate from the 26 December embedding study below.

Compare three operations on 50 million 96-dimensional float32 vectors.
The 26 December study uses one and two RTX PRO 6000 Blackwell GPUs
and eight physical CPU cores. Use the ordered input from the original comparison, seed 42, and one
fit per configuration. This is a resident study. No saved initial coordinates
are supplied. PCA has no separate column.

| Column | Timed operation | Input already in RAM |
|---|---|---|
| KNN | Index construction, query routing, search, merging and host result assembly | Feature matrix |
| t-SNE | Public fit including PCA initialization, affinity preparation and all 750 iterations | Feature matrix and KNN |
| Fuzzy UMAP | Public fit including fuzzy graph construction, spectral initialization and all 200 epochs | Feature matrix and KNN |

The timer covers the public function through the return of host coordinates.
Graph checks and repair performed inside that call count toward its time.
Input staging, the independent recall audit, coordinate export, quality
assessment and plotting take place outside the timers. Peak worker RSS,
the largest simultaneous sum of GPU memory and the highest peak on any
card are sampled separately for each operation. The resident matrix and
any objects still held in memory contribute to those peaks.

Use the [published measurements](results/figure6.csv) with `render.R`.
The figure omits failed fits and explains their outcomes. The one-card
cuML t-SNE fit could not allocate another 12.4 GB of GPU memory. The
UMAP fit returned at least one nonfinite coordinate, reported as
[NVIDIA/cuML issue 9042](https://github.com/NVIDIA/cuml/issues/9042). The saved output
checks do not distinguish a failure in initialization from one in
optimization. Neither attempt duration represents a successful fit.

### Storage traffic and allocation

The Linux worker samples the storage counters in `/proc/self/io` just
before and after each operation. The fit clock excludes the counter reads.
The counters cover the R process, including its native threads. They exclude
input staging, the independent quality audit and the later coordinate export.
They measure storage activity that Linux attributes to the process. A cached
read can therefore contribute zero bytes. These numbers do not measure
network traffic or the physical writes inside an SSD.

The resource record reports reads, writes and cancelled writes separately.
Missing or inaccessible counters appear as `null` in the exported record.
The workspace sampler reports peak allocated disk space independently.
Per-device measurements follow CUDA device order. The importer matches the
monitor columns to those devices by UUID and omits hardware identifiers
from the published records.

## Interpreting the quality checks

The 2,000-row panel measures trustworthiness, continuity and neighbor
preservation at 10, 30 and 100 neighbors **within the panel**. The full-layout
check uses 128 different queries. For each query it searches all 50 million
embedded points and counts how many of the 30 closest points also belong to
the exact input-space top 30. This gives 3,840 possible matches. The 64
even positions in the sorted query list also have a separate subtotal.
These queries were used previously, so they do not provide an independent
test of changes chosen after examining their scores.

Both workers exclude the query itself and resolve equal distances by
ascending input row number. The post-fit audit uses bounded blocks and
verifies the layout checksum on a second pass. The private quality record stores
the 30 selected IDs, overlap and cutoff tie status per query. The public
summary retains the overlap counts, ties and checksums of the ID lists. Compare paired
counts on the same rows. This measures preservation in the embedding.
KNN recall measures the accuracy of the input graph separately. Older
records without this audit retain only their original quality measures.

For an independent check of the 30 nearest rows in each saved layout,
use the [standalone layout audit](layout-audit/README.md). It reads the
same interleaved coordinates and returns ordered row IDs for comparison
against the exact input neighbors. Run it outside the timed fit. Keep
any additional diagnostic queries separate from the 128 used for the
published comparison.

The [all-row retention check](layout-audit/README.md#all-row-retention-of-a-supplied-graph)
compares the saved graph with each layout over all 50 million rows.
See the [t-SNE comparison](layout-audit/retention.md) for the effect of
changing the numerical solver and the starting coordinates. This
diagnostic does not change which fits qualify for the scaling figure.

## CPU placement

The first one- and two-card fits used the first eight distinct physical
cores allowed by the host. Both selected 0 through 7, outside the GPUs'
reported affinity. The revised launcher prefers cores local to the
allocated cards, within the host CPU mask. It records the effective
selection in `cpu-binding.json`. The launcher recognizes both plain and
underlined GPU column headings in the topology table. A malformed
matrix stops preparation before the timed fit. Repeat the one-card control alongside
any two-card retest. Neither the availability of local CPU cores nor a
speed benefit is guaranteed.

## Estimators

The R worker calls `fastEmbedR::precompute_knn()` once. This uses the native
faissR CUDA interface. It calls `fastEmbedR::tsne(x, nn = graph, ...)` and
`fastEmbedR::umap(x, nn = graph, ...)` on a common graph. The t-SNE fit uses
30 neighbors, perplexity 30, 250 exaggerated and 500 ordinary iterations.
Its native PCA initializer may use a single card even in a multi-GPU fit.
UMAP computes a fresh spectral start. The fit receipts record the actual
initializers, schedules, graph preparation and device assignments.

On eligible two-card builds, faissR can rerank the NN-descent candidates
on the card that owns each query and search the other half with CAGRA.
Each card still accounts for all rows. The checks distinguish local reranks
from remote searches and record both transfer volumes and memory estimates.
Comparing the two search strategies on a pair of cards measures the effect
of the algorithm. Measuring the effect of adding a card requires a separate
one-card control on the same build.

The RAPIDS worker builds 31 columns with cuVS all-neighbors, places the
self entry first and checks the other 30 neighbors. It passes that graph
to each public cuML estimator. It explicitly requests
[cuML t-SNE with PCA](https://docs.nvidia.com/cuml/latest/api/generated/cuml.manifold.TSNE/)
because cuML otherwise initializes randomly. It requests
[cuML UMAP with spectral initialization](https://docs.nvidia.com/cuml/latest/api/generated/cuml.manifold.UMAP/).
Other package-specific settings, including the UMAP minimum distance, can
differ. This comparison measures workflows with native initialization.
It does not isolate optimizer differences under identical starting coordinates.

With precomputed neighbors the two cuML fits run on one GPU. Show each
at that allocation only. The integrated cuVS plus cuML workflow is a separate
end-to-end comparison in [rapids-integrated-8gpu](../rapids-integrated-8gpu/).
Do not subtract a separately measured neighbor time from it.

## Matched graph for scaling tests

For a controlled scaling series, save a trusted, audited rank-30
`fastEmbedR_knn` result once with `saveRDS(graph, path, compress = FALSE)`.
Use the same input prefix and row order described below. Record its
SHA-256 at generation and set both variables in each native allocation
before calling the worker.

```sh
export FER_FIGURE6_GRAPH_RDS="$PWD/frozen.rds"
export FER_FIGURE6_GRAPH_SHA256="$pinned_graph_digest"
```

KNN remains a separate timed operation. The worker audits that result,
releases it, verifies the saved file against the pinned digest, then checks
the supplied graph and its recall before either embedding timer starts.
It recomputes 63,840 Euclidean distances on the 128 audit queries and
2,000 evaluation rows. The maximum absolute error must be below 0.0001.
No supplied initialization is used. The importer rejects different frozen
files, different query results and mixed graph policies in one series.
It also checks that each method repaired the same numbers of rows and
groups under the same policy at every GPU count. t-SNE and UMAP may
use different repair settings. The measured graph file had 12,000,002,858
bytes and SHA-256
`372c42ffaf7f28fb18dbdd9a3a0af3cc5253d965243e9403e62ee26e1869a3b7`.
A newly built graph can differ. Record its own checksum and share that
exact file across all device counts in a new series.
Keep the graph private. Only the evidence belongs in this repository.

Leave both variables unset to repeat the original workflow, in which each
allocation embeds its own newly computed graph. Such runs can differ in
neighbor identities even at the same recall. The separate RAPIDS worker
continues to use its own cuVS graph.

## Reproduction

The 26 December study used [faissR at c438a0c](https://github.com/tkcaccia/faissR/commit/c438a0c2c2d3cf50b71cd101269b781895b90518)
and [fastEmbedR at 870c479](https://github.com/tkcaccia/fastEmbedR/commit/870c4795d691b8f9e9fc242982d88376022f07d1).
The SHA-256 of the input source manifest was
`4e6bc659ebc3453bef262e337c1ba4257604b54cf0807fd390946fbf95f059a3`.
The [23 December results and scripts](https://github.com/tkcaccia/fastEmbed-extra/tree/a97224989874fa33db56c5e2c35b3dff7231aee1/benchmarks/deep1b50m-cuda-scaling/resident-current)
used a separately built graph per allocation. Keep the two studies separate.
The pinned R image includes cuVS 26.06. The standalone RAPIDS estimators
use cuVS and cuML 26.12.00. The comparison is between complete workflows.

Use [compute-qualification/runtime](../compute-qualification/runtime/) with
`--resident-worker` to build the two R packages from clean, recorded commits
and compile the validator. The RAPIDS arm uses the separate 26.12.00 image
in the original [one-card specification](../resident-paired-20261211/jobs-1e60f79ebe4c/nvidia-rtx-pro-6000-g1.json).
Neither R package needs Python. The companion study uses Python
for the RAPIDS Python API, data preparation, monitoring and scoring.

In each fresh allocation stage the worker, `prepare-worker.sh`, `cpu_binding.py`, `inputs.py`,
the two files `input-receipt.json` and `exact-50m.csv` from the archived
[shared inputs](../resident-paired-20261211/runner-source/shared/), and the
common `monitor.py` and `publish_worker.py` from compute-qualification.
For the R fit also stage `trace-io.py`, `runtime/restore.sh` and the R files `measure.R`,
`resident-common.R`, `load-validator.R`, `knn.R` and `embeddings.R`.
For RAPIDS stage `rapids.py`. The source fbin is the 100M mod-10 sample.
Only the first 50M vectors are used. To generate that matrix from the
[original Yandex DEEP file](https://big-ann-benchmarks.com/neurips21.html#benchmark-datasets),
take zero-based rows 9, 19, 29 and so on through 499,999,999. The input to
the worker has the 100M-row header, with the same stride through 999,999,999.
The selected 19.2 GB payload excludes the eight-byte header. Its SHA-256 is
`31f974fbc76702e06cd07fb639f313440313745ff2870d20c54d6d0a13c61890`. Verify their exact SHA-256 and panel
identities before fitting. Use private directories and a bounded allocation.
Each command below runs in its own fresh directory.

```sh
python3 -Bu publish_worker.py "$output" --require fit/complete.json \
  --require fit-ssd.jsonl --require monitor/resource-audit.json -- \
  python3 -IBu trace-io.py bash worker.sh "$source_fbin" \
  "$runtime" "$receipt_sha" "$source_sha" "$cards" "$fit_limit_seconds"

python3 -Bu publish_worker.py "$output" --require fit/complete.json \
  --require monitor/resource-audit.json -- bash rapids-worker.sh \
  "$source_fbin" "$fit_limit_seconds"
```

The optional external sampler runs once per second. It reports allocated
bytes in the private temporary directory separately from the staged graph
and worker files. Use the simultaneous total for peak workspace. Do not
add the individual maxima. The importer keeps only complete observations
inside each measured call. These observations exclude the installed
runtime and remote input and may miss short peaks. They measure space,
not read or write traffic. Historical runs without this sampler have no
workspace estimate.

Audit KNN recall on 128 fixed queries against all 50M rows, including
64 held-out queries. Both mean recalls must exceed 0.99. Check complete,
finite coordinates and evaluate ranks within the same separate 2,000 rows.
Keep failed attempts and audit evidence. Never convert a failed fit into
an elapsed time or express an allocation count as the number of GPUs used
by every stage.

For each R allocation, collect `records/` and provider `job-status.json`
with id, status, flavor, started and finished. Import using the independently
verified SHA-256 of the builder's sources.json and the first UTC start date.

```sh
python3 -B import_receipts.py --source-sha256 "$source_sha" \
  --run-date "$run_date" --output native.csv --resources resources.json "$one" "$two"
python3 -B import_rapids.py --pair --native native.csv --rapids "$rapids_one" \
  --output verified-comparison.csv
Rscript --vanilla render.R verified-comparison.csv figure6.pdf pair
```

To prepare the complete release from the two verified R runs and the recorded one-card RAPIDS attempt,
use an empty destination path. The exporter runs both importers and
records the settings, stage timings, memory measurements, recall and
layout scores alongside the plotting data. It excludes coordinate files.

```sh
python3 -B evidence.py --pair --source-sha256 "$source_sha" --run-date "$run_date" \
  --output "$release" --rapids "$rapids_one" "$one" "$two"
(cd "$release" && sha256sum -c SHA256SUMS)
Rscript --vanilla render.R "$release/figure6.csv" figure6.pdf pair
```

The cuVS KNN curve reuses the one- and two-card 11 December KNN timings.
For those two points only, the memory window covers the entire KNN
worker group. The new one-card cuVS graph is checked independently for
the two cuML fits. Every row preserves its source job, measurement date
and memory scope. No old embedding time enters this comparison.

The published comparison requires exactly the one- and two-GPU allocations.
Without the pair option, the full-study importer and renderer require all four
allocations. Both protocols require a complete ledger including explicit
unsupported configurations, memory failures and rejected layouts. The older supplied-start study can only
be rendered in historical mode. Its separate PCA timer cannot be added to
its old t-SNE fits. Its UMAP times also exclude spectral initialization.

## Offline checks

```sh
d=$(mktemp -d)
bash build-validator.sh "$d/validator.so"
Rscript --vanilla test-measure.R "$d/validator.so"
Rscript --vanilla test-knn.R
Rscript --vanilla test-embeddings.R
Rscript --vanilla test-render.R
python3 -B test-cpu-binding.py
python3 -B test-inputs.py
python3 -B test-rapids.py
python3 -B test-import-receipts.py
python3 -B test-import-rapids.py
python3 -B test-workspace.py
python3 -B test-evidence.py
```

The fixture tests check timing boundaries, validation and rendering.
Only completed device runs provide performance measurements.
