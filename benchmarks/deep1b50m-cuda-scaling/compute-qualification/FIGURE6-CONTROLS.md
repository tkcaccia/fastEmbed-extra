# Figure 6 evidence for the multi-GPU comparison

## Which builds and measurements apply

The December 11 Figure 6 runs used faissR
`57f5dccfcbb174be611ac115f4c2c463d661df8a` and fastEmbedR
`f642d6c0058168ed99407828ad4cd9634967f27a`. The December 22 candidate
trees contain local changes on faissR `72223c7995fa1a0ef0b74ef2ec8b2d2b14c8b1ec`
and fastEmbedR `ecae1ad6c32a8564d18bf4535667df314570184c`.
The historical measurements establish the behavior of the December 11 builds.
They cannot establish the performance or quality of the current candidates.

Figure 6 measured one resident fit per configuration on RTX PRO 6000 Blackwell
Server Edition GPUs with eight CPU cores. The input was the first 50 million
rows of the stride-ten Deep1B selection, with 96 float32 features. Embedding
times exclude KNN, output export and scoring. The t-SNE run used 30 neighbors,
perplexity 30, supplied random coordinates, 250 early-exaggeration iterations
and 500 ordinary iterations. Its time excludes PCA.

## Where time went

| Recorded interval in seconds | Four GPUs | Eight GPUs |
| --- | ---: | ---: |
| faissR KNN, full call | 481.847 | 510.010 |
| Slowest shard index build | 262.831 | 256.792 |
| Query read and search | 214.067 | 249.545 |
| Candidate merge, almost entirely concurrent with search | 28.089 | 42.730 |
| fastEmbedR UMAP, full call from saved KNN | 275.824 | 247.028 |
| Graph validation, repair and materialization | 118.463 | 106.112 |
| Fuzzy graph construction | 112.902 | 103.244 |
| Supplied start loading | 3.215 | 3.367 |
| Optimizer call | 41.244 | 34.305 |
| Synchronization within the optimizer | 22.742 | 16.386 |
| fastEmbedR t-SNE, full call from saved KNN | 253.871 | 208.882 |
| Graph validation, repair and materialization | 120.544 | 104.076 |
| Supplied start loading | 3.098 | 3.894 |
| Optimizer call | 130.229 | 100.912 |
| Native iteration completion within the optimizer | 106.881 | 75.002 |

Each CAGRA shard searched all 50 million queries. Doubling the GPU count
cut the reference rows per card from 12.5 million to 6.25 million, while
total shard-query evaluations rose from 200 million to 400 million.
The merge overlapped search for 28.087 and 42.728 seconds, respectively.
Adding the merge clock to search would double count that work. At eight
GPUs, UMAP spent 212.723 seconds outside the optimizer. The t-SNE iteration
completion timer can include previously dispatched asynchronous GPU work.
It does not isolate the attraction, FFT or communication cost.

## What the cuML quality comparison establishes

Both UMAP workflows used the same verified input and supplied 2D float32
start drawn uniformly from [−10, 10) with seed 42. Both used Euclidean
distance, 200 fuzzy epochs, minimum distance 0.1, spread 1, learning rate
1, repulsion strength 1 and five negative samples. Neither timed spectral
initialization. The following graph differences limit interpretation.

* faissR built CAGRA with NN-descent, degrees 32/64, width 4, queue 384 and
  batches of 4,096. It exported 30 distinct non-self neighbors per row.
  Exact-reference recall@30 on 64 held-out queries was 0.99844 on four
  cards and 1.00000 on eight. Before embedding, exact CPU duplicate repair
  changed 18,512 and 18,702 rows, respectively. UMAP used one repair slot,
  t-SNE two. The eight-card UMAP fuzzy graph had 2,598,971,120 entries.
* Figure 6 used cuVS all-neighbors and a separate cuML layout on one GPU.
  The graph had 31 columns, including self at zero distance in the first
  column. On eight cards the exporter recorded zero self insertions or
  relocations. This self-column check differs from duplicate repair.
  The separate cuML run has no recorded neighborhood scores.
* On December 22, integrated cuML 26.12.00 used internal NN-descent with
  32 clusters, overlap 4, degrees 64/128 and 31 requested neighbors.
  Its fuzzy graph contained 2,599,136,008 entries. The internal directed
  KNN rows were unavailable for self and recall audits. The integrated
  fit took 1,382.39 seconds including KNN. The older Figure 6 stage sums
  were 757.04 seconds for the R packages and 1,424.59 seconds for RAPIDS.

The fixed 2,000-row evaluation ranked neighbors within that sample.
Integrated cuML scored 0.85573 for trustworthiness@30 and 27.225% for
preservation@30. Historical eight-card fastEmbedR scored 0.81891 and
23.830%. These differences describe two workflows. Attributing them to
the optimizer requires a fresh comparison using identical directed neighbor
IDs and distances, repair policy, initial coordinates and scoring rows.
Comparing fuzzy weights on that same input separates graph construction
from subsequent layout differences.

## Evidence locations

Paths below are relative to `fastEmbed-extra/benchmarks/deep1b50m-cuda-scaling/`.
The historical directory is `resident-paired-20261211/`.

* `source-lock.tsv`, `README.md`, `figure4-resident-rtx.csv` and
  `runner-source/ARCHIVE-MAP.tsv` within the historical directory.
* Under its `verified-receipts/native-rtx-pro-6000-g{4,8}/`, use
  `native-log-proof.json`, `source-lock.tsv`, `full/input.json`,
  `full/native-{knn,umap,tsne}/result.json`, `full/native-knn/recall.json`
  and `full/native-umap/logged-quality.json`. The RAPIDS controls and
  self checks are in `verified-receipts/nvidia-rtx-pro-6000-g8/full/nvidia-{knn,umap}/result.json`.
* The archived runners are `runner-source/resident-native-v3/native/fit.R`,
  `runner-source/resident-native-v3/pair.py`, `runner-source/shared/native/embedding-neighbors.R`
  and `runner-source/shared/nvidia/worker.py`.
* The companion working tree contains `rapids-integrated-8gpu/RESULTS.md`,
  `rapids-integrated-8gpu/integrated.py` and `rapids-integrated-8gpu/verify_scores.py`.
  The local integrated receipt is `figure6-rapids-e2e-20261222/review35/results/fit.json`
  beside the candidate workspace, with `review35/score-recheck.json` for verification.
