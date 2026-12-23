# Local qualification of the multi-GPU candidates

All timings below came from one GeForce RTX 5060 Ti on Chiamaka. The
multi-GPU candidates require a separate test on physical devices. These
measurements do not replace Figure 6. All datasets are prefixes of the
stride-ten, phase-nine Deep1B input. KNN was excluded from UMAP timings.

## Selective search in faissR

One million query rows were sent through four spatial partitions, one
partition at a time. Each resident cuVS CAGRA index was built once through
the faissR file interface and reused across the two search policies. Both
policies used NN-descent, degree 64, intermediate degree 128, queue 384 and
width 4. A native routing rule identified which partitions to visit. Each
policy kept the original 4,096-row query batch boundaries. The policy order
alternated across partitions.

| Measurement | All partitions | Adaptive |
|---|---:|---:|
| Query and partition combinations | 4,000,000 | 2,451,971 |
| Search calls summed over the four partitions, s | 112.581 | 67.986 |
| Construction plus search, s | 136.131 | 91.536 |
| Longest partition search, s | 28.732 | 18.335 |
| Recall at 30 on 512 screening queries | 99.9935% | 99.8893% |
| Recall at 30 on 1,024 separate queries | 99.9805% | 99.9089% |

Searching fewer partitions saved 39.6% of the search time. The adaptive
search recovered 30,692 of the 30,720 exact held-out neighbors. Searching
every partition recovered 30,714. Physical pruning and pruning the same
candidates after the search gave identical panel IDs. The validator checked
200,011,101 candidates, including the additional slot used to exclude self
matches. Every batch passed the ID and distance checks. Peak sampled
process RAM was 1,367.6 MiB and total device usage was 2,094 MiB across
the combined run. These are shared peaks, not per-policy savings.

Each search timer includes reading the packed queries, transfers and
return conversion. The 23.550 s construction cost is counted once for
each hypothetical separate workflow. Center fitting, calibration, routing,
input packing, final merging and graph writes are outside these clocks.
Only the evaluation rows were merged. This is a search benchmark with
full query coverage. A production decision requires end-to-end timing.

The frozen policy also covered 15,353 of 15,360 exact neighbor positions
at 10M and 7,677 of 7,680 at 50M with four partitions. These are upper
bounds on search recall. The larger checks evaluated routing alone.
[Methods and controls](knn-routing/README.md) · [GPU search](knn-routing/local/README.md)

## UMAP

Each run processed all rows for 200 epochs from the same start within each
pair. The pair representation stores an edge once and evaluates both
directions. The four-update method divides each block of at most 4,096
pairs into four contiguous intervals. After each interval all vertices
receive their combined update. Later intervals therefore use newer
coordinates. The sampling dates, epoch learning rate, five negative draws
per positive and random keys were the same. Minimum distance was 0.1.
Scores use exact ranks among the same 2,000 sampled rows at each size.
Neighbor preservation is the fraction of the original 30 nearest neighbors
also present in the two-dimensional neighborhood.

| Rows | Updates per epoch | Optimizer, s | RAM, MiB | VRAM, MiB | Trustworthiness | Continuity | Preservation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1M | 1 | 2.755 | 447 | 1,077 | 0.8454 | 0.8700 | 26.67% |
| 1M | 4 | 3.414 | 447 | 1,077 | 0.8685 | 0.8688 | 29.07% |
| 10M | 1 | 35.510 | 510 | 3,085 | 0.8141 | 0.8340 | 24.24% |
| 10M | 4 | 35.737 | 510 | 3,084 | 0.8546 | 0.8486 | 27.02% |
| 50M | 1 | 199.903 | 824 | 11,963 | 0.8125 | 0.8301 | 22.92% |
| 50M | 4 | 188.177 | 824 | 11,973 | 0.8256 | 0.8363 | 24.61% |

At 1M the times are medians, scores are means and sampled peaks are
maxima over three seeds. The larger sizes use one seed. The clocks exclude
loading, graph construction, initialization and output. RAM is process
RSS, VRAM is whole-device use during the optimizer, and both are sampled.
The paired graphs occupy 2.14 GB at 10M and 10.80 GB at 50M. Their
separate CPU construction calls took 27.51 and 152.51 seconds with three
workers. We checked every endpoint, weight range and vertex degree.

The one-update packed control reproduced the corresponding 1M directed
CSR coordinates byte for byte for all three seeds. The four-update
candidate preserved more neighbors at every size, with slightly lower
mean continuity at 1M. It took 23.9% longer at 1M. The 5.9% saving at
50M is below the 10% adoption criterion and a single run cannot establish
repeatability. On multiple devices it also needs four reductions and
four layout exchanges per epoch. Retain the one-update default.

A separate 1M test with eight source-row groups reduced mean continuity to
0.8635. Splitting every row into four intervals took 6.15 s on seed 42.
Neither is a default candidate. These tests support update frequency as
one contributor to the earlier cuML quality difference. They cannot
establish a ranking against cuML on the newer graphs.

At epoch 100, four balanced partitions required 35.28% of remote rows
for positive edges and 99.9992% including negative samples. Retain global
coordinate exchange and investigate sparse return of positive updates.
[Protocol](blocks/README.md) · [Communication counts](blocks/locality/README.md)

## t-SNE and further hardware checks

At perplexity 30 and 30 non-self neighbors the conditional probabilities
are uniform. The candidate stores IDs and supplies the common coefficient
directly to the attraction kernel. Graph storage drops from 12 to 4 bytes
per edge with float32 distances, excluding the output and FFT workspace.
On a 1M graph the kernel check used four unequal ranges on one device.
The relative force error against 30 million materialized weights was
5.99 × 10⁻⁸. The maximum absolute difference was 1.14 × 10⁻¹². The
weighted route remains available for wider support. A row without a
non-self neighbor now fails explicitly in the CUDA affinity kernel.

The next allocation should test 1, 2 and 4 real GPUs. Measure routing and
graph output as part of KNN, fresh spectral setup and communication as
part of UMAP, and setup plus all 750 iterations for t-SNE. Compare a
fixed global FFT grid with and without distributed interpolation. Record
each rank's work and maximum elapsed time. Do not change defaults until
the complete timings, memory and quality meet the adoption criteria.
[Matched t-SNE controls](tsne-tuning/README.md)

## Verification

The final CUDA test build passed 1,149 checks and skipped 14 tests requiring
additional hardware or features. The CPU-only test invocation passed 741
checks with 47 skips. An earlier diagnostic build used CPU-only Faiss
alongside CUDA and cuVS. Four tests requiring GPU Faiss failed. Rebuilding
faissR against the configured GPU library in an isolated directory resolved
all four. The separate adaptive faissR build compiled and passed native
routing replay. Its integrated multi-GPU code has not yet run on hardware.

The 10M and 50M UMAP measurements used the first successful CUDA build,
before additional failure-handling changes. The final build reproduced
both 1M layouts exactly on seed 42. We saved the larger runs' original
source and timing identities separately. We have not repeated them with
the final error-handling changes.
