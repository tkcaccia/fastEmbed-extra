# Multi-GPU KNN, UMAP and t-SNE on Deep1B

## Decision

Keep sharded CAGRA for a single self-search. Retain CUDA graph construction
and device exchange for further testing. The largest observed UMAP time
saving came from moving graph preparation onto the GPUs. Four cards
accelerated both embedding optimizers. Setup and communication outweighed
that benefit for the complete t-SNE call and for UMAP with a fresh start.
There is no basis here for changing the published 50M results or promising
a four-card speedup at 50M.

## What was tested

The [build](https://huggingface.co/jobs/tkcaccia/6b2af00e1ba84414f28b4b07)
and [four-card job](https://huggingface.co/jobs/tkcaccia/6b2af212b24e6835cb60498f)
completed. Four RTX PRO 6000 Blackwell Server Edition cards were allocated for
236.682 seconds. The job left no compute contexts.

The tested code used faissR 0.1.3 and fastEmbedR 0.2 with candidate changes
on commits `72223c7` and `ecae1ad`. The paired experiment used cuML 26.06.00.
The [Figure 6 analysis](FIGURE6-CONTROLS.md) identifies the older builds and
the separate integrated 50M comparison. The current run used the first
131,075 rows for partial partitions, then 1,000,000 rows from the same
stride-ten Deep1B input. All 15 full 2D layouts passed the finite-row check.

These are one-pass resident measurements in fixed order. The KNN calls
include construction, search and merging. The embedding calls exclude KNN
and the separately timed neighbor repair. UMAP times include the indicated
graph preparation. A supplied start excludes spectral calculation. The fresh
route computes its own CUDA diffusion start. t-SNE uses supplied coordinates
and excludes PCA. The controls use 30 neighbors, t-SNE perplexity 30 with
250 + 500 iterations, and 200 UMAP epochs. The scaling runs resolved
UMAP minimum distance to 0.01. The separate cuML comparison used 0.1.

## One-million-row elapsed seconds

| Full call | 1 GPU | 2 GPUs | 4 GPUs | 1 to 4 speedup |
|---|---:|---:|---:|---:|
| CAGRA KNN, standard partitioning | 14.870 | 8.965 | 6.029 | 2.47× |
| UMAP, CPU graph and supplied start, CUDA optimizer | 5.337 | 5.404 | 5.466 | 0.98× |
| UMAP, CUDA graph and supplied start | 1.797 | 2.057 | 1.577 | 1.14× |
| UMAP, CUDA graph and fresh initialization | 2.039 | 2.653 | 2.129 | 0.96× |
| t-SNE, 256 × 256 grid | 2.064 | 2.400 | 2.344 | 0.88× |
| t-SNE, 1,024 × 1,024 grid | 2.836 | 3.330 | 3.306 | 0.86× |

| Four-card call | Peak process RAM, GiB | Peak total VRAM, GiB |
|---|---:|---:|
| KNN, sharded | 4.56 | 4.83 |
| KNN, hybrid | 4.66 | 5.30 |
| UMAP, CPU graph and supplied start | 5.36 | 5.11 |
| UMAP, CUDA graph and supplied start | 4.12 | 5.57 |
| UMAP, CUDA graph and fresh initialization | 4.17 | 5.13 |
| t-SNE, 256 × 256 | 4.18 | 4.86 |
| t-SNE, 1,024 × 1,024 | 4.19 | 5.37 |

RAM is sampled process RSS. Total VRAM is the largest simultaneous sum of
whole-device readings. This includes retained contexts. Short peaks may
fall between samples. These values do not measure additional allocations
by one kernel. The full audit gives all counts and per-card samples.

### KNN

Four independent shards had a build time of 3.141 s and search plus merge
time of 2.884 s. Building two shards and copying each once halved total
query work from four to two million shard queries. Search plus merge took
1.532 s, down 46.9%. The two longer builds took 5.659 s including 0.007 s
for copies. The 7.195 s total was 19.3% slower than four-way sharding.
The hybrid route could benefit a reused index with many query batches.
Repeated queries were outside this test.

Exact recall@30 was measured on 128 screening queries and 128 separate
held-out queries against the million-row reference. The one-card scores
were 0.99193 and 0.99974. Two-way sharding scored 1.00000 and 0.99948.
Four-way sharding scored 1.00000 in both groups. The hybrid scored
1.00000 and 0.99922. Each embedding reused the one-card graph.

### UMAP

With the supplied start, switching from host graph preparation to CUDA
construction and retention reduced the four-card call from 5.466 to 1.577 s
(3.47×). That comparison changes the graph builder and storage path. The
same CUDA route went from 1.797 to 1.577 s as the card count increased.
The device exchange handled about 22.5 million remote edge records. Each
GPU owned about 12.6 million of 50.3 million directed edges. CUDA may stage
peer copies through host RAM depending on the interconnect.

The supplied-start optimizer fell from 0.714 to 0.444 s, including 0.203 s
of synchronization on four cards. With a fresh start, initialization rose
from 0.019 to 0.561 s. This is the next scaling bottleneck to isolate.
The 1-, 2- and 4-card layout hashes agreed within each route. The CPU-built
and GPU-built graphs had the same edge count and different layout hashes.
See the rounding check below before drawing a quality conclusion.

### t-SNE

On the 256 × 256 grid, each GPU handled 250,000 rows of interpolation
and 7.5 million directed attraction entries. A single global FFT kept one
embedding. The optimizer fell from 1.698 to 1.172 s. The whole call took
0.280 s longer. With the larger grid, the capacity rule kept repulsion on
the coordinator. Comparing these two grid sizes cannot isolate the effect
of distributing interpolation. The next control should hold both the grid
and GPU count fixed. The largest short-test relative movement difference
at 1M was below 0.00000252. After 750 iterations the unaligned
relative coordinate differences ranged from 13.1% to 14.7%. The layouts
were not identical. Trustworthiness at 30 neighbors was 0.89804 and
0.89761 on one and four GPUs with the smaller grid.

## Why cuML preserved more neighbors

All quality scores below use exact ranks **within the same fixed 2,000-row
evaluation sample** drawn from full one-million-row embeddings. They measure
neighborhood structure. They are separate from the full-reference KNN
recall checks. Trustworthiness penalizes false neighbors in 2D. Continuity
penalizes lost neighbors. Preservation counts overlap with the original
30 nearest neighbors.

| Single-card 200-epoch layout, minimum distance 0.1 | Trustworthiness | Continuity | Preservation |
|---|---:|---:|---:|
| fastEmbedR, coordinated updates | 0.84342 | 0.87440 | 26.75% |
| RAPIDS cuML | 0.87347 | 0.86849 | 29.95% |
| fastEmbedR, coordinated updates on cuML's graph | 0.84608 | 0.87210 | 26.78% |

Both programs received the same 30 non-self neighbors, Euclidean distances
and initial float32 positions. No rows changed during duplicate repair.
cuML also received its self column. The membership calibration matched
log₂(31) in cuML and log₂(30) in fastEmbedR on 20,367 shared one-way edges.
The [matched protocol](../quality-matched/README.md) describes the solver
and replay. The graphs shared 50,300,064 directed edges. cuML contributed
another 10,082. Their mean absolute difference on shared weights was 0.001725.

Using cuML's exported graph in fastEmbedR recovered 18 of the 1,922
additional preserved neighbor positions out of 60,000 possible positions.
That recovered 0.94% of the overlap gap and 8.9% of the trustworthiness gap.
The evidence points primarily to how coordinates move during optimization.
cuML led on trustworthiness and preservation at 10, 30 and 100 neighbors.
fastEmbedR scored higher on continuity at each of those sizes. This is a
single cloud seed. The retrieved cloud archive stores outcome metrics and
hashes. It does not contain the original coordinates for fresh scoring.

## Local follow-up on Chiamaka

The cloud build preceded the correction below. In float32, evaluating
the fuzzy union of one and another membership could round just below one.
That postpones an edge's first scheduled update. The corrected expression
returns exactly one whenever either membership is exactly one. On a fixed
2,101-row Deep1B fixture, affected closest-neighbor edges fell from 284
to zero. On the 131,075-row CUDA screen, CPU- versus GPU-built graph movement
differed by 18.26% before the change and matched after it. The KNN graph
was regenerated for these short screens and differed by two directed fuzzy
entries across runs. A stricter check replayed exactly the same one-million-row graph and
start through both builds. The number of closest neighbors with sub-unit
weights fell from 104,920 to zero. After five epochs, the relative L2
difference in movement between GPU- and CPU-built graphs fell from 0.178972
to 0.000000199. Two of the million rows differed after the correction,
with a maximum absolute difference of 0.000330. This isolates the scheduling
effect without assuming the long runs should match coordinate for coordinate. The correction has yet to run on multiple
GPUs or on Metal.

On Chiamaka the full local fits shared a graph, initial positions
and minimum distance 0.1. Only the optimizer and seeds 42, 43 and 44
varied. The starting layout and evaluation row hashes match the cloud run.
The local CAGRA indices and distances have different hashes from the cloud.
Use paired differences within each experiment.

| Mean over three seeds, at 30 neighbors | Trustworthiness | Continuity | Preservation |
|---|---:|---:|---:|
| Coordinated, one update per epoch | 0.84539 | 0.86998 | 26.67% |
| Epoch updates with float32 accumulation | 0.84243 | 0.86731 | 26.47% |
| In-place CUDA updates | 0.87413 | 0.86754 | 30.09% |

In-place updates improved preservation and trustworthiness for all three
seeds. Mean continuity declined slightly. The float32 control used
the same CUDA interface, sampling function and edge schedule as the
in-place mode. Accumulating a whole epoch of moves in float32 instead
of fixed point did not close the gap. Changing when coordinates become
visible to other updates had a much larger effect. Atomic in-place
updates can depend on thread order. They cannot simply be applied
independently on multiple GPUs without reconciling their layouts.

The local GPU was free at launch. Unrelated processes began during the
local evaluation. The workers exited successfully and every coordinate
file passed the checks. The two resource monitors failed their final
exclusive-device checks because other contexts remained. Local speed,
memory and utilization figures are excluded.

I also tested advancing the source coordinate within each edge's
positive and negative updates while keeping the shared snapshot fixed.
This probe kept the existing number of collective operations. Over the
same three seeds it scored 0.84349 trustworthiness, 0.87109 continuity
and 26.30% preservation. I rejected the change. Edge-local movement alone
did not recover the local neighborhood advantage. The worker completed
all three layouts. Its original harness omitted the stage markers expected
by the timing monitor, so no timing is reported. The follow-up runner
now emits these markers. The probe is separate from both package patches.

The next multi-GPU test should compare shorter synchronized blocks within
an epoch against the current once-per-epoch update. Match the graph, starts,
random draws, seed, edge order and full schedule. Measure time spent in
collective operations and any loss of continuity. This test would show
whether additional communication buys enough quality to justify its cost.
